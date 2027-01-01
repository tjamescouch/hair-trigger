import Foundation
import UniformTypeIdentifiers
import WebKit

/// Serves the bundled web build and the downloaded checkpoint on `hair-trigger://app/...`.
final class LocalSchemeHandler: NSObject, WKURLSchemeHandler {
    private let webRoot: URL
    private let checkpointURL: URL

    init(webRoot: URL, checkpointURL: URL) {
        self.webRoot = webRoot
        self.checkpointURL = checkpointURL
    }

    func webView(_ webView: WKWebView, start urlSchemeTask: WKURLSchemeTask) {
        guard let url = urlSchemeTask.request.url else {
            urlSchemeTask.didFailWithError(NSError(domain: "HairTrigger", code: 3, userInfo: [NSLocalizedDescriptionKey: "missing URL"]))
            return
        }
        let path = url.path.isEmpty || url.path == "/" ? "/index.html" : url.path
        let fileURL: URL
        if path == "/checkpoints/\(CheckpointStore.filename)" {
            fileURL = checkpointURL
        } else {
            let relative = String(path.drop(while: { $0 == "/" }))
            fileURL = webRoot.appendingPathComponent(relative)
        }
        guard FileManager.default.fileExists(atPath: fileURL.path) else {
            let resp = HTTPURLResponse(url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: ["Content-Type": "text/plain"])!
            urlSchemeTask.didReceive(resp)
            urlSchemeTask.didReceive(Data("not found".utf8))
            urlSchemeTask.didFinish()
            return
        }
        do {
            let data = try Data(contentsOf: fileURL, options: [.mappedIfSafe])
            let mime = mimeType(for: fileURL)
            let headers = [
                "Content-Type": mime,
                "Content-Length": String(data.count),
                "Cache-Control": "no-cache",
                "Access-Control-Allow-Origin": "*",
            ]
            let resp = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: headers)!
            urlSchemeTask.didReceive(resp)
            urlSchemeTask.didReceive(data)
            urlSchemeTask.didFinish()
        } catch {
            urlSchemeTask.didFailWithError(error)
        }
    }

    func webView(_ webView: WKWebView, stop urlSchemeTask: WKURLSchemeTask) {}

    private func mimeType(for url: URL) -> String {
        switch url.pathExtension.lowercased() {
        case "html": return "text/html; charset=utf-8"
        case "js", "mjs": return "text/javascript; charset=utf-8"
        case "json": return "application/json"
        case "css": return "text/css"
        case "png": return "image/png"
        case "jpg", "jpeg": return "image/jpeg"
        case "svg": return "image/svg+xml"
        case "ico": return "image/x-icon"
        case "vrm", "glb", "npz", "bin": return "application/octet-stream"
        case "wasm": return "application/wasm"
        default:
            if let type = UTType(filenameExtension: url.pathExtension), let mime = type.preferredMIMEType {
                return mime
            }
            return "application/octet-stream"
        }
    }
}
