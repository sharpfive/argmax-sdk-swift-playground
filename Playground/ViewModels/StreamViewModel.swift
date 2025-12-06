import Foundation
import SwiftUI
import ArgmaxSDK
import Argmax
import WhisperKit
import CoreAudio
import Starscream

import AVFAudio

#if os(iOS)
import ActivityKit
#endif

/// An `ObservableObject` that manages the state and logic for real-time audio streaming and transcription.
/// This view model acts as the primary interface between the SwiftUI views and the underlying transcription services.
///
/// ## Core Responsibilities
///
/// - **State Management:** Holds `@Published` properties for transcription results, including confirmed text,
///   hypotheses, and audio energy levels. These properties are observed by SwiftUI views to drive UI updates.
///
/// - **Transcription Lifecycle:** It orchestrates the entire streaming process by interacting with the
///   `ArgmaxSDKCoordinator`. It is responsible for setting up the audio sources, which can include a primary
///   stream from a selected input device (like a microphone) and an optional secondary stream from a
///   system audio process on macOS.
///
/// ### Starting and Stopping a Stream
///
/// The key functionality of this view model is to manage the `LiveTranscriber` provided by the `ArgmaxSDKCoordinator`.
///
/// - **`startTranscribing(options:)`:** This method initiates the transcription process. It retrieves the
///   `liveTranscriber` from the `sdkCoordinator` and begins listening for audio from the currently configured
///   stream sources (such as a microphone or system audio tap). It then consumes the transcription results
///   asynchronously, updating its `@Published` properties as new hypotheses and confirmations arrive.
///
/// - **`stopTranscribing()`:** This method gracefully terminates the stream. It calls the necessary methods on
///   the `liveTranscriber` to stop the audio processing and cancel any ongoing transcription tasks, ensuring
///   that resources are properly released.
///
/// ## Dependencies
///
/// - **`ArgmaxSDKCoordinator`:** Injected via the SwiftUI environment, this provides access to the configured
///   `LiveTranscriber` instance.
///
/// - **`AudioProcessDiscoverer` / `AudioDeviceDiscoverer`:** (macOS only) These are used to determine which
///   audio sources are available for streaming.
class StreamViewModel: ObservableObject {
    #if os(macOS)
    private let energyHistoryLimit = 512
    #else
    private let energyHistoryLimit = 256
    #endif
    // Stream Results - per-stream data for UI
    @Published var deviceResult: StreamResult?
    @Published var systemResult: StreamResult?
    
    // Live Activity Management (iOS only)
    #if os(iOS)
    let liveActivityManager: LiveActivityManager
    #endif
    
    #if os(macOS)
    let audioProcessDiscoverer: AudioProcessDiscoverer
    #endif
    let audioDeviceDiscoverer: AudioDeviceDiscoverer
    let sdkCoordinator: ArgmaxSDKCoordinator
    
    private var streamTasks: [Task<Void, Never>] = []
    // Throttle guards to avoid overwhelming the UI with high-frequency updates
    private var lastEnergyUpdateAt: TimeInterval = 0
    private var lastHypothesisUpdateAtBySource: [String: TimeInterval] = [:]
    #if os(iOS)
    private var lastLiveActivityAudioUpdate: TimeInterval = 0
    private var lastAudioDataReceived: TimeInterval = 0
    private var interruptionMonitoringTask: Task<Void, Never>?
    #endif
    
    // Currently active streaming sources, set only in startTranscribing
    private var curActiveStreamSrcs: [any StreamSourceProtocol] = []
    private var confirmedresultCallback: ((String, TranscriptionResultPro) -> Void)?
    
    // Compute active stream sources
    private func computeActiveStreamSrcs() async throws -> [any StreamSourceProtocol] {
        #if os(macOS)
        // Set up stream 1 from device
        var result: [any StreamSourceProtocol] = []
        if let selectedDeviceID = audioDeviceDiscoverer.selectedDiviceID {
            // Validate device exists and is available before creating stream
            let availableDevices = AudioProcessor.getAudioDevices()
            if availableDevices.contains(where: { $0.id == selectedDeviceID }) {
                Logging.debug("Creating device stream for valid device ID: \(selectedDeviceID)")
                let newDeviceSource = ArgmaxStreamType.device(selectedDeviceID)
                result.append(ArgmaxSource(streamType: newDeviceSource))
            } else {
                // Device is not available - this will cause format validation crash
                let deviceName = audioDeviceDiscoverer.selectedAudioInput
                Logging.error("Selected device '\(deviceName)' (ID: \(selectedDeviceID)) is not available in current audio devices")
                throw StreamingError.deviceNotAvailable(deviceName: deviceName)
            }
        }
        // Set up stream 2 from selected process(macOS only)
        if let processTapper = audioProcessDiscoverer.processTapper {
//            print(processTapper.au)
            // Validate the selected process is still running before creating stream
            let selectedProcess = audioProcessDiscoverer.selectedProcessForStream
            if selectedProcess != .noAudio {
                // Check if process is still running by updating its status
                selectedProcess.updateIsRunning()
                if selectedProcess.isRunning {
                    Logging.debug("Creating process stream for valid process: \(selectedProcess.name)")
                    // Move ProcessTapper startTapStream to background to avoid blocking main thread
                    let (tapperStream, tapperContinuation) = await Task.detached {
                        return processTapper.startTapStream()
                    }.value
                    result.append(
                        CustomSource(id: "ProcessTapper", audioStream: tapperStream, audioContinuation: tapperContinuation)
                    )
                } else {
                    // Process is no longer running
                    Logging.error("Selected process '\(selectedProcess.name)' is no longer running")
                    throw StreamingError.processNotAvailable(processName: selectedProcess.name)
                }
            }
        }
        #else
        // Set up microphone device for iOS
        var result: [any StreamSourceProtocol] = [ArgmaxSource(streamType: .device())]
        #endif
        return result
    }
    
    #if os(macOS)
    init(sdkCoordinator: ArgmaxSDKCoordinator, audioProcessDiscoverer: AudioProcessDiscoverer, audioDeviceDiscoverer: AudioDeviceDiscoverer) {
        self.sdkCoordinator = sdkCoordinator
        self.audioProcessDiscoverer = audioProcessDiscoverer
        self.audioDeviceDiscoverer = audioDeviceDiscoverer
    }
    #else
    init(sdkCoordinator: ArgmaxSDKCoordinator, audioDeviceDiscoverer: AudioDeviceDiscoverer, liveActivityManager: LiveActivityManager) {
        self.sdkCoordinator = sdkCoordinator
        self.audioDeviceDiscoverer = audioDeviceDiscoverer
        self.liveActivityManager = liveActivityManager
    }
    #endif
    
    /// Contains all transcription data for a single stream including text results, timing information, and audio energy data
    struct StreamResult {
        var title: String = ""
        var confirmedSegments: [TranscriptionSegment] = []
        var hypothesisSegments: [TranscriptionSegment] = []
        var customVocabularyResults: VocabularyResults = [:]
        var streamEndSeconds: Float?
        var bufferEnergy: [Float] = []
        var streamTimestampText: String {
            guard let end = streamEndSeconds else {
                return ""
            }
            return "[0 --> \(String(format: "%.2f", end))] "
        }
    }
    
    /// Clears all transcription results for both device and system streams
    func clearAllResults() {
        Task { @MainActor in
            deviceResult = nil
            systemResult = nil
            deepgramText = ""
            deepgramSpeakerSegments = []
        }
    }
    
    /// Sets a callback function to be invoked when transcription results are confirmed
    /// - Parameter confirmedresultCallback: Callback function that receives the source ID and transcription result
    func setConfirmedResultCallback(confirmedresultCallback: @escaping (String, TranscriptionResultPro) -> Void) {
        self.confirmedresultCallback = confirmedresultCallback
    }

    /// Starts transcription for all active stream sources concurrently
    /// - Parameter options: Decoding options to configure the transcription process
    /// - Throws: `StreamingError` if no sources are selected or if audio devices/processes are not available
    func startTranscribing(options: DecodingOptionsPro) async throws {
        // Compute and store active stream sources only once at the start
        curActiveStreamSrcs = try await computeActiveStreamSrcs()
        let activeStreamSrc = curActiveStreamSrcs
        await MainActor.run {
            deviceResult = nil
            systemResult = nil
        }
        guard !activeStreamSrc.isEmpty else {
            throw StreamingError.noSourcesSelected
        }
        
        guard let transcriber = sdkCoordinator.liveTranscriber else {
            throw WhisperError.transcriptionFailed("No transcriber found")
        }

        setupDeepgram()

        
        // Initialize UI state for all streams in one MainActor call to avoid animation stutter
        await MainActor.run {
            for src in activeStreamSrc {
                #if os(macOS)
                if self.isDeviceSource(src.id) {
                    self.deviceResult = StreamResult(
                        title: "Device: \(audioDeviceDiscoverer.selectedAudioInput)"
                    )
                } else {
                    self.systemResult = StreamResult(
                        title: "System: \(audioProcessDiscoverer.selectedProcessForStream.name)"
                    )
                }
                #else
                if self.isDeviceSource(src.id) {
                    self.deviceResult = StreamResult(
                        title: ""
                    )
                }
                #endif
            }
        }
        
        // Start live activity for stream mode (iOS only)
        #if os(iOS)
        do {
            try await liveActivityManager.startActivity()
            await startInterruptionMonitoring()
        } catch {
            Logging.error("Failed to start live activity: \(error)")
        }
        #endif

        let localIsDeepgramMode = self.isDeepgramMode

        // Start all streams concurrently
        for src in activeStreamSrc {
            let task = Task.detached {
                do {
                    // Register stream on background queue to avoid blocking UI
                    // Add validation to prevent invalid audio device formats
                    if let argmaxSrc = src as? ArgmaxSource {
                        Logging.debug("Registering stream \(src.id) with device: \(argmaxSrc.streamType)")
                        // Log device info for debugging
                        if case .device(let deviceID) = argmaxSrc.streamType {
                            Logging.debug("Device ID: \(String(describing: deviceID))")
                        }
                    }

                    try await transcriber.registerStream(
                        streamSource: src,
                        options: options
                    ) { [weak self] audioData in
                        if let self, self.isDeepgramMode {
                            await self.updateDeepgram(with: audioData)
                        }
                        if let src = src as? ArgmaxSource {
                            await self?.updateAudioMetrics(for: src, audioData: audioData)
                        }
                    }

                    if localIsDeepgramMode {
                        return
                    }

                    // Consume transcription results
                    for try await result in try await transcriber.startTranscription(for: src) {
                        if localIsDeepgramMode == true {
                            return
                        }
                        await self.handleResult(result, for: src.id)
                    }
                } catch {
                    Logging.error("Stream \(src.id) failed: \(error)")
                    // Notify on main actor about stream failure
                    await MainActor.run {
                        // You could set a property here to show error in UI
                        Logging.error("Stream initialization failed for \(src.id)")
                    }
                }
            }
            self.streamTasks.append(task)
            
        }
    }

    var isDeepgramMode = true

    /// Stops all active transcription streams and cleans up resources
    func stopTranscribing() {
        Task.detached {
            guard let transcriber = self.sdkCoordinator.liveTranscriber else {
                return
            }
            // First stop and remove all streams
            for source in self.curActiveStreamSrcs {
                do {
                    try await transcriber.stopAndRemoveStream(for: source)
                } catch {
                    Logging.error("Failed to stop stream \(source): \(error)")
                }
            }
            
            // Then cancel all stream consuming tasks
            for task in self.streamTasks {
                task.cancel()
            }
            
            await MainActor.run {
                self.streamTasks.removeAll()
                self.curActiveStreamSrcs.removeAll()
            }
            
            // Stop live activity (iOS only)
            #if os(iOS)
            await self.liveActivityManager.stopActivity()
            await self.stopInterruptionMonitoring()
            #endif
            
            Logging.debug("Stopped all transcription streams")
        }
    }
    
    // MARK: - Private Helpers
    
    private func isDeviceSource(_ sourceId: String) -> Bool {
        return sourceId.starts(with: "device")
    }
    
    @MainActor
    private func updateStreamResult(sourceId: String, updateBlock: (StreamResult) -> StreamResult) {
        if isDeviceSource(sourceId) {
            let old = deviceResult ?? StreamResult()
            deviceResult = updateBlock(old)
        } else {
            let old = systemResult ?? StreamResult()
            systemResult = updateBlock(old)
        }
    }
    
    private func mergeVocabularyResults(
        existing: inout VocabularyResults,
        newResults: VocabularyResults
    ) {
        guard !newResults.isEmpty else { return }
        for (key, occurrences) in newResults {
            if var stored = existing[key] {
                stored.append(contentsOf: occurrences)
                existing[key] = stored
            } else {
                existing[key] = occurrences
            }
        }
    }
    
    @MainActor
    private func handleResult(_ result: LiveResult, for sourceId: String) {
        switch result {
        case .hypothesis(_, _, let hypothesisResult):
            let now = Date().timeIntervalSince1970
            let last = lastHypothesisUpdateAtBySource[sourceId] ?? 0
            // Update at most 10 times per second per source
            guard now - last >= 0.1 else { return }
            lastHypothesisUpdateAtBySource[sourceId] = now
            updateStreamResult(sourceId: sourceId) { oldResult in
                var newResult = oldResult
                newResult.hypothesisSegments = hypothesisResult.hypothesisSegments
                mergeVocabularyResults(
                    existing: &newResult.customVocabularyResults,
                    newResults: hypothesisResult.customVocabularyResults
                )
                return newResult
            }
            
            // Update live activity with new hypothesis
            #if os(iOS)
            Task {
                await liveActivityManager.updateContentState { oldState in
                    var state = oldState
                    let highlightedHypothesis = HighlightedTextView.createHighlightedAttributedString(
                        segments: deviceResult?.hypothesisSegments ?? [],
                        customVocabularyResults: deviceResult?.customVocabularyResults ?? [:],
                        font: .body,
                        foregroundColor: .primary
                    )
                    state.currentHypothesis = highlightedHypothesis
                    return state
                }
            }
            #endif
            
        case .confirm(_, let seconds, let confirmedResult):
            updateStreamResult(sourceId: sourceId) { oldResult in
                var newResult = oldResult
                newResult.confirmedSegments += confirmedResult.segments
                newResult.streamEndSeconds = Float(seconds)
                mergeVocabularyResults(
                    existing: &newResult.customVocabularyResults,
                    newResults: confirmedResult.customVocabularyResults
                )
                return newResult
            }
            if let confirmedresultCallback = self.confirmedresultCallback {
                confirmedresultCallback(sourceId, confirmedResult)
            }
        }
    }

    @MainActor
    private func updateAudioMetrics(for source: ArgmaxSource, audioData: [Float]) {
        #if os(iOS)
        // Update last audio data received timestamp
        lastAudioDataReceived = Date().timeIntervalSince1970
        #endif
        
        if case .device = source.streamType, let whisperKitPro = self.sdkCoordinator.whisperKit {
            let now = Date().timeIntervalSince1970
            guard now - lastEnergyUpdateAt >= 0.1 else { return }
            lastEnergyUpdateAt = now

            // Limit the amount of energy samples passed to the UI for performance
            let energies = whisperKitPro.audioProcessor.relativeEnergy
            let newBufferEnergy = Array(energies.suffix(self.energyHistoryLimit))
            let sampleCount = whisperKitPro.audioProcessor.audioSamples.count
            let audioSeconds = Double(sampleCount) / Double(WhisperKit.sampleRate)

            updateStreamResult(sourceId: source.id) { oldResult in
                var newResult = oldResult
                newResult.bufferEnergy = newBufferEnergy
                return newResult
            }
            
            #if os(iOS)
            // Update live activity with audio seconds (throttled to once per second)
            if liveActivityManager.isActivityRunning && now - lastLiveActivityAudioUpdate >= 1 {
                lastLiveActivityAudioUpdate = now
                
                Task {
                    await liveActivityManager.updateContentState { oldState in
                        var state = oldState
                        state.audioSeconds = audioSeconds
                        state.isInterrupted = false
                        return state
                    }
                }
            }
            #endif
        }
    }
    
    #if os(iOS)
    /// Starts monitoring for audio interruptions using a background task
    @MainActor
    private func startInterruptionMonitoring() {
        lastAudioDataReceived = Date().timeIntervalSince1970
        
        interruptionMonitoringTask = Task.detached { [weak self] in
            while !Task.isCancelled {
                await self?.checkForInterruption()
                // Check every 200ms, data should keep following for every 100ms
                try? await Task.sleep(nanoseconds: 200_000_000)
            }
        }
    }
    
    /// Stops the interruption monitoring task
    @MainActor
    private func stopInterruptionMonitoring() {
        interruptionMonitoringTask?.cancel()
        interruptionMonitoringTask = nil
    }
    
    /// Checks if audio has been interrupted and updates live activity accordingly
    private func checkForInterruption() async {
        await MainActor.run {
            guard liveActivityManager.isActivityRunning else { return }
            
            let now = Date().timeIntervalSince1970
            let timeSinceLastAudio = now - lastAudioDataReceived
            let isInterrupted = timeSinceLastAudio > 0.5
            
            if isInterrupted {
                Task {
                    await liveActivityManager.updateContentState { oldState in
                        var state = oldState
                        state.isInterrupted = true
                        return state
                    }
                }
                stopInterruptionMonitoring()
            }
        }
    }
    #endif

    // MARK: Deepgram
    private let jsonDecoder: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }()

    let deepgramAPIKey = "Token 501cb84346fc277c0f488b845abccbe9d36ca347"
    @Published var deepgramText = ""
    @Published var deepgramSpeakerSegments: [DeepgramSpeakerSegment] = []

    private lazy var socket: Starscream.WebSocket = {
        let url = URL(string: "wss://api.deepgram.com/v1/listen?encoding=linear16&sample_rate=16000&channels=1&model=nova&smart_format=true&filler_words=true&diarize=true")!
        var urlRequest = URLRequest(url: url)
        urlRequest.setValue(deepgramAPIKey, forHTTPHeaderField: "Authorization")
        return WebSocket(request: urlRequest)
    }()

    func setupDeepgram() {
        socket.delegate = self
        socket.connect()
    }

    @WebSocketActor
    func updateDeepgram(with audioData: [Float]) {
        // Convert Float32 [-1.0, 1.0] to Int16 [-32768, 32767] for Deepgram's linear16 encoding
        let int16Data = audioData.withUnsafeBufferPointer { floatBuffer in
            var int16Array = [Int16](repeating: 0, count: floatBuffer.count)
            for i in 0..<floatBuffer.count {
                // Clamp to valid range and convert to Int16
                let sample = max(-1.0, min(1.0, floatBuffer[i]))
                int16Array[i] = Int16(sample * 32767.0)
            }
            return Data(bytes: int16Array, count: int16Array.count * MemoryLayout<Int16>.size)
        }

        socket.write(data: int16Data)
    }
}

enum StreamingError: Error, LocalizedError {
    case noSourcesSelected
    case deviceNotAvailable(deviceName: String)
    case processNotAvailable(processName: String)
    
    var errorDescription: String? {
        switch self {
        case .noSourcesSelected:
            return "No stream sources available to start transcription"
        case .deviceNotAvailable(let deviceName):
            return "Selected audio device '\(deviceName)' is not available"
        case .processNotAvailable(let processName):
            return "Selected audio process '\(processName)' is not available"
        }
    }
    
    var alertTitle: String {
        switch self {
        case .noSourcesSelected:
            return "No Audio Source Selected"
        case .deviceNotAvailable:
            return "Audio Device Not Available"
        case .processNotAvailable:
            return "Audio Process Not Available"
        }
    }
    
    var alertMessage: String {
        switch self {
        case .noSourcesSelected:
            return "Select at least one source"
        case .deviceNotAvailable(let deviceName):
            return "The selected audio device '\(deviceName)' is not available. Please select a different device."
        case .processNotAvailable(let processName):
            return "The selected audio process '\(processName)' is no longer running. Please select a different process."
        }
    }
}

extension StreamViewModel: WebSocketDelegate
{
    func didReceive(
        event: Starscream.WebSocketEvent,
        client: any Starscream.WebSocketClient
    ) {
        print("didReceive: \(event)")
        switch event {
        case .text(let text):
            let jsonData = Data(text.utf8)

            // First, check the response type
            guard let json = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any],
                  let type = json["type"] as? String else {
                print("didReceive: serialization failed")
                return
            }

            // Only process "Results" type responses, ignore "Metadata" and others
            guard type == "Results" else {
                print("didReceive: Ignoring Deepgram response type: \(type)")
                return
            }

            do {
                let response = try jsonDecoder.decode(DeepgramResponse.self, from: jsonData)
                let transcript = response.channel.alternatives.first!.transcript
                print("didReceive: decoded - isFinal: \(response.isFinal), transcript: '\(transcript)', isEmpty: \(transcript.isEmpty)")

                if response.isFinal && !transcript.isEmpty {
                    // Update StreamResult with Deepgram response
                    Task { @MainActor in
                        self.updateStreamResult(sourceId: "device-deepgram") { oldResult in
                            var newResult = oldResult

                            // Convert Deepgram response to TranscriptionSegment
                            let wordTimings: [WordTiming]? = response.channel.alternatives.first?.words.map { word in
                                WordTiming(
                                    word: word.punctuatedWord,
                                    tokens: [],
                                    start: Float(word.start),
                                    end: Float(word.end),
                                    probability: Float(word.confidence)
                                )
                            }

                            let segment = TranscriptionSegment(
                                text: transcript,
                                words: wordTimings
                            )

                            newResult.confirmedSegments.append(segment)

                            if let duration = response.duration, let start = response.start {
                                newResult.streamEndSeconds = Float(start + duration)
                            }

                            return newResult
                        }
                    }

                    // Parse and accumulate speaker segments
                    if let words = response.channel.alternatives.first?.words, !words.isEmpty {
                        let speakerSegments = words.groupBySpeaker()

                        Task { @MainActor in
                            self.deepgramSpeakerSegments.append(contentsOf: speakerSegments)
                        }
                    }
                } else {
                    print("didReceive: empty Results")
                }
            } catch {
                print("didReceive: Failed to decode Deepgram Results response: \(error)")
            }
        case .error(let error):

            Task { @MainActor in
                self.deepgramText += "\n\nError: \(String(describing: error))\n\n"
            }
        default:
            print("didReceive: unknown event")
            Task { @MainActor in
                self.deepgramText += "\n\nUnknown Event: \(event)\n\n"
            }
            break
        }
    }
}


@globalActor actor WebSocketActor {
    static let shared = WebSocketActor()
}

// MARK: - Deepgram Response Models

/// Complete response from Deepgram WebSocket API
struct DeepgramResponse: Codable {
    let type: String
    let channelIndex: [Int]?
    let duration: Double?
    let start: Double?
    let isFinal: Bool
    let speechFinal: Bool?
    let channel: Channel
    let metadata: Metadata?
    let fromFinalize: Bool?

    // CodingKeys - let convertFromSnakeCase handle the mapping
    enum CodingKeys: String, CodingKey {
        case type
        case channelIndex
        case duration
        case start
        case isFinal
        case speechFinal
        case channel
        case metadata
        case fromFinalize
    }

    // Custom decoder that handles metadata failures gracefully
    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        type = try container.decode(String.self, forKey: .type)
        channelIndex = try? container.decode([Int].self, forKey: .channelIndex)
        duration = try? container.decode(Double.self, forKey: .duration)
        start = try? container.decode(Double.self, forKey: .start)
        isFinal = (try? container.decode(Bool.self, forKey: .isFinal)) ?? false
        speechFinal = try? container.decode(Bool.self, forKey: .speechFinal)
        channel = try container.decode(Channel.self, forKey: .channel)
        fromFinalize = try? container.decode(Bool.self, forKey: .fromFinalize)

        // Try to decode metadata, but if it fails, just set it to nil
        metadata = try? container.decode(Metadata.self, forKey: .metadata)
    }

    struct Channel: Codable {
        let alternatives: [Alternative]
    }

    struct Alternative: Codable {
        let transcript: String
        let confidence: Double
        let words: [Word]
    }

    struct Word: Codable {
        let word: String
        let start: Double
        let end: Double
        let confidence: Double
        let speaker: Int?
        let punctuatedWord: String
    }

    struct Metadata: Codable {
        let requestId: String
        let modelInfo: [String: ModelInfo]?
        let modelUuid: String?

        struct ModelInfo: Codable {
            let name: String
            let version: String
            let arch: String
        }
    }
}

// MARK: - Deepgram Speaker Segment

/// Represents a continuous segment of speech from a single speaker
struct DeepgramSpeakerSegment: Identifiable, Equatable {
    let id = UUID()
    let speaker: Int
    let text: String
    let startTime: Double
    let endTime: Double
    let words: [DeepgramWord]
    let confidence: Double

    static func == (lhs: DeepgramSpeakerSegment, rhs: DeepgramSpeakerSegment) -> Bool {
        lhs.id == rhs.id
    }
}

/// Simplified word representation for UI display
struct DeepgramWord: Identifiable {
    let id = UUID()
    let word: String
    let punctuatedWord: String
    let start: Double
    let end: Double
    let confidence: Double
    let speaker: Int?

    init(from word: DeepgramResponse.Word) {
        self.word = word.word
        self.punctuatedWord = word.punctuatedWord
        self.start = word.start
        self.end = word.end
        self.confidence = word.confidence
        self.speaker = word.speaker
    }
}

// MARK: - Speaker Grouping Helper

extension Array where Element == DeepgramResponse.Word {
    /// Groups consecutive words by speaker into speaker segments
    func groupBySpeaker() -> [DeepgramSpeakerSegment] {
        guard !isEmpty else { return [] }

        var segments: [DeepgramSpeakerSegment] = []
        var currentSpeaker: Int?
        var currentWords: [DeepgramWord] = []
        var currentText: [String] = []

        for word in self {
            let speaker = word.speaker ?? -1

            // Check if we need to start a new segment
            if let current = currentSpeaker, current != speaker {
                // Create segment from accumulated words
                if !currentWords.isEmpty {
                    let segment = DeepgramSpeakerSegment(
                        speaker: current,
                        text: currentText.joined(separator: " "),
                        startTime: currentWords.first?.start ?? 0,
                        endTime: currentWords.last?.end ?? 0,
                        words: currentWords,
                        confidence: currentWords.map(\.confidence).reduce(0, +) / Double(currentWords.count)
                    )
                    segments.append(segment)
                }

                // Reset for new speaker
                currentWords = []
                currentText = []
            }

            currentSpeaker = speaker
            currentWords.append(DeepgramWord(from: word))
            currentText.append(word.punctuatedWord)
        }

        // Add final segment
        if !currentWords.isEmpty, let speaker = currentSpeaker {
            let segment = DeepgramSpeakerSegment(
                speaker: speaker,
                text: currentText.joined(separator: " "),
                startTime: currentWords.first?.start ?? 0,
                endTime: currentWords.last?.end ?? 0,
                words: currentWords,
                confidence: currentWords.map(\.confidence).reduce(0, +) / Double(currentWords.count)
            )
            segments.append(segment)
        }

        return segments
    }
}

