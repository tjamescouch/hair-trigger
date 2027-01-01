import SwiftUI
import WebKit

struct GameView: UIViewControllerRepresentable {
    func makeUIViewController(context: Context) -> GameViewController {
        GameViewController()
    }

    func updateUIViewController(_ uiViewController: GameViewController, context: Context) {}
}

final class GameViewController: UIViewController, WKScriptMessageHandler, WKNavigationDelegate {
    private var webView: WKWebView!
    private var schemeHandler: LocalSchemeHandler!

    override func viewDidLoad() {
        super.viewDidLoad()
        view.backgroundColor = .black

        let webRoot = Bundle.main.resourceURL!.appendingPathComponent("www", isDirectory: true)
        schemeHandler = LocalSchemeHandler(webRoot: webRoot, checkpointURL: CheckpointStore.shared.finalURL)

        let config = WKWebViewConfiguration()
        config.allowsInlineMediaPlayback = true
        config.mediaTypesRequiringUserActionForPlayback = []
        config.setURLSchemeHandler(schemeHandler, forURLScheme: "hair-trigger")
        config.userContentController.add(self, name: "hairTriggerNative")

        let mem = ProcessInfo.processInfo.physicalMemory
        let ready = CheckpointStore.shared.isComplete
        let bootJS = """
        window.__HT_IOS_APP__ = {
          platform: "ios",
          physicalMemoryBytes: \(mem),
          checkpointReady: \(ready ? "true" : "false"),
          checkpointUrl: "hair-trigger://app/checkpoints/\(CheckpointStore.filename)",
          expectedBytes: \(CheckpointStore.expectedBytes)
        };
        """
        config.userContentController.addUserScript(WKUserScript(source: bootJS, injectionTime: .atDocumentStart, forMainFrameOnly: true))

        webView = WKWebView(frame: view.bounds, configuration: config)
        webView.navigationDelegate = self
        webView.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        webView.scrollView.contentInsetAdjustmentBehavior = .never
        webView.isOpaque = false
        webView.backgroundColor = .black
        view.addSubview(webView)

        CheckpointStore.shared.onProgress = { [weak self] received, total, resumed in
            self?.emit([
                "type": "checkpointProgress",
                "receivedBytes": received,
                "totalBytes": total,
                "resumed": resumed,
            ])
        }

        NotificationCenter.default.addObserver(self, selector: #selector(memoryWarning), name: UIApplication.didReceiveMemoryWarningNotification, object: nil)

        let start = URL(string: "hair-trigger://app/index.html?model=ht")!
        webView.load(URLRequest(url: start))
    }

    @objc private func memoryWarning() {
        webView.evaluateJavaScript("window.dispatchEvent(new Event('ht-ios-memory-warning'))", completionHandler: nil)
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard let body = message.body as? [String: Any], let type = body["type"] as? String else { return }
        if type == "ensureCheckpoint" {
            CheckpointStore.shared.ensureDownloaded { [weak self] result in
                switch result {
                case .success:
                    self?.emit([
                        "type": "checkpointReady",
                        "checkpointUrl": "hair-trigger://app/checkpoints/\(CheckpointStore.filename)",
                    ])
                case .failure(let error):
                    self?.emit([
                        "type": "checkpointError",
                        "error": error.localizedDescription,
                    ])
                }
            }
        }
    }

    private func emit(_ payload: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: payload),
              let json = String(data: data, encoding: .utf8) else { return }
        let js = "window.dispatchEvent(new CustomEvent('ht-ios-native', { detail: \(json) }))"
        webView.evaluateJavaScript(js, completionHandler: nil)
    }
}
