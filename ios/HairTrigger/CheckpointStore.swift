import Foundation

/// Downloads the Hair Trigger Lily 85M checkpoint into Application Support.
/// The IPA does not ship the 338 MB file. A partial download is kept and resumed with a Range request.
final class CheckpointStore: NSObject, URLSessionDataDelegate {
    static let shared = CheckpointStore()

    static let filename = "hair_trigger_lily_85m.npz"
    static let expectedBytes: Int64 = 338_357_786
    static let remoteURL = URL(string: "https://huggingface.co/tjamescouch/hair-trigger-lily-85m/resolve/b54091a6f4725bee4a8a9fb111c88f5ba36a9f14/hair_trigger_lily_85m.npz")!

    private let queue = DispatchQueue(label: "hairtrigger.checkpoint")
    private var session: URLSession!
    private var task: URLSessionDataTask?
    private var fileHandle: FileHandle?
    private var received: Int64 = 0
    private var resumed = false
    private var waiters: [(Result<URL, Error>) -> Void] = []
    var onProgress: ((Int64, Int64, Bool) -> Void)?

    private override init() {
        super.init()
        let config = URLSessionConfiguration.default
        config.waitsForConnectivity = true
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 60 * 60
        session = URLSession(configuration: config, delegate: self, delegateQueue: nil)
    }

    var supportDir: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let dir = base.appendingPathComponent("HairTrigger", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    var finalURL: URL { supportDir.appendingPathComponent(Self.filename) }
    var partialURL: URL { supportDir.appendingPathComponent(Self.filename + ".partial") }

    var isComplete: Bool {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: finalURL.path),
              let size = attrs[.size] as? NSNumber else { return false }
        return size.int64Value == Self.expectedBytes
    }

    func ensureDownloaded(completion: @escaping (Result<URL, Error>) -> Void) {
        queue.async {
            if self.isComplete {
                DispatchQueue.main.async { completion(.success(self.finalURL)) }
                return
            }
            self.waiters.append(completion)
            if self.task != nil { return }
            self.startDownloadLocked()
        }
    }

    private func startDownloadLocked() {
        let existing = (try? FileManager.default.attributesOfItem(atPath: partialURL.path)?[.size] as? NSNumber)?.int64Value ?? 0
        received = existing
        resumed = existing > 0
        if !FileManager.default.fileExists(atPath: partialURL.path) {
            FileManager.default.createFile(atPath: partialURL.path, contents: nil)
        }
        do {
            fileHandle = try FileHandle(forWritingTo: partialURL)
            try fileHandle?.seekToEnd()
        } catch {
            finishLocked(.failure(error))
            return
        }
        var request = URLRequest(url: Self.remoteURL)
        if existing > 0 {
            request.setValue("bytes=\(existing)-", forHTTPHeaderField: "Range")
        }
        DispatchQueue.main.async {
            self.onProgress?(self.received, Self.expectedBytes, self.resumed)
        }
        task = session.dataTask(with: request)
        task?.resume()
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse, completionHandler: @escaping (URLSession.ResponseDisposition) -> Void) {
        guard let http = response as? HTTPURLResponse else {
            completionHandler(.cancel)
            finish(.failure(NSError(domain: "HairTrigger", code: 1, userInfo: [NSLocalizedDescriptionKey: "checkpoint response was not HTTP"])))
            return
        }
        if http.statusCode == 200 && received > 0 {
            // Server ignored Range: start over.
            queue.async {
                try? self.fileHandle?.close()
                try? FileManager.default.removeItem(at: self.partialURL)
                FileManager.default.createFile(atPath: self.partialURL.path, contents: nil)
                self.fileHandle = try? FileHandle(forWritingTo: self.partialURL)
                self.received = 0
                self.resumed = false
            }
        } else if http.statusCode != 200 && http.statusCode != 206 {
            completionHandler(.cancel)
            finish(.failure(NSError(domain: "HairTrigger", code: http.statusCode, userInfo: [NSLocalizedDescriptionKey: "HTTP \(http.statusCode) fetching the HT checkpoint"])))
            return
        }
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        queue.async {
            do {
                try self.fileHandle?.write(contentsOf: data)
                self.received += Int64(data.count)
                let rec = self.received
                let resumed = self.resumed
                DispatchQueue.main.async {
                    self.onProgress?(rec, Self.expectedBytes, resumed)
                }
            } catch {
                dataTask.cancel()
                self.finishLocked(.failure(error))
            }
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        queue.async {
            try? self.fileHandle?.close()
            self.fileHandle = nil
            self.task = nil
            if let error {
                // Keep the partial file so the next launch can resume.
                self.finishLocked(.failure(error))
                return
            }
            let size = (try? FileManager.default.attributesOfItem(atPath: self.partialURL.path)[.size] as? NSNumber)?.int64Value ?? 0
            if size != Self.expectedBytes {
                self.finishLocked(.failure(NSError(domain: "HairTrigger", code: 2, userInfo: [NSLocalizedDescriptionKey: "checkpoint is \(size) bytes, expected \(Self.expectedBytes)"])))
                return
            }
            do {
                if FileManager.default.fileExists(atPath: self.finalURL.path) {
                    try FileManager.default.removeItem(at: self.finalURL)
                }
                try FileManager.default.moveItem(at: self.partialURL, to: self.finalURL)
                self.finishLocked(.success(self.finalURL))
            } catch {
                self.finishLocked(.failure(error))
            }
        }
    }

    private func finish(_ result: Result<URL, Error>) {
        queue.async { self.finishLocked(result) }
    }

    private func finishLocked(_ result: Result<URL, Error>) {
        let pending = waiters
        waiters.removeAll()
        DispatchQueue.main.async {
            pending.forEach { $0(result) }
        }
    }
}
