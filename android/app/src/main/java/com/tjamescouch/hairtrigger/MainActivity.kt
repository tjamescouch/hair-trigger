package com.tjamescouch.hairtrigger

import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.ComponentCallbacks2
import android.os.Bundle
import android.webkit.JavascriptInterface
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.webkit.WebViewAssetLoader
import androidx.webkit.WebViewCompat
import androidx.webkit.WebViewFeature
import org.json.JSONObject

class MainActivity : ComponentActivity() {
    private lateinit var webView: WebView
    private lateinit var store: CheckpointStore
    private lateinit var assetLoader: WebViewAssetLoader

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        store = CheckpointStore(this)
        store.onProgress = { received, total, resumed ->
            emit(
                JSONObject()
                    .put("type", "checkpointProgress")
                    .put("receivedBytes", received)
                    .put("totalBytes", total)
                    .put("resumed", resumed),
            )
        }

        assetLoader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(this))
            .addPathHandler("/checkpoints/", WebViewAssetLoader.InternalStoragePathHandler(this, store.directory))
            .build()

        val root = FrameLayout(this)
        webView = WebView(this)
        root.addView(
            webView,
            FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT),
        )

        val webViewVersion = currentWebViewVersion()
        if (webViewMajor(webViewVersion) in 1 until 121) {
            val banner = TextView(this).apply {
                text = "This phone's Android System WebView is $webViewVersion. Hair Trigger needs WebView 121 or later for WebGPU. Update Android System WebView, then reopen the app. No orders are played until the model can run."
                setTextColor(0xFFFFFFFF.toInt())
                setBackgroundColor(0xCC000000.toInt())
                setPadding(32, 32, 32, 32)
            }
            root.addView(
                banner,
                FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT),
            )
        }
        setContentView(root)

        webView.settings.javaScriptEnabled = true
        webView.settings.domStorageEnabled = true
        webView.settings.mediaPlaybackRequiresUserGesture = false
        webView.settings.allowFileAccess = false
        webView.settings.allowContentAccess = false
        webView.addJavascriptInterface(NativeBridge(), "HairTriggerNative")
        webView.webViewClient = object : WebViewClient() {
            override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? {
                return assetLoader.shouldInterceptRequest(request.url)
            }
        }

        val bootJs = bootScript()
        if (WebViewFeature.isFeatureSupported(WebViewFeature.DOCUMENT_START_SCRIPT)) {
            WebViewCompat.addDocumentStartJavaScript(webView, bootJs, setOf("https://appassets.androidplatform.net"))
        }

        webView.loadUrl("https://appassets.androidplatform.net/assets/index.html?model=ht")
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        // TRIM_MEMORY_RUNNING_LOW is 10. The named constant is deprecated on newer SDKs.
        if (level >= 10) {
            webView.post {
                webView.evaluateJavascript("window.dispatchEvent(new Event('ht-android-memory-warning'))", null)
            }
        }
    }

    override fun onLowMemory() {
        super.onLowMemory()
        webView.post {
            webView.evaluateJavascript("window.dispatchEvent(new Event('ht-android-memory-warning'))", null)
        }
    }

    private fun bootScript(): String {
        val mem = physicalMemoryBytes()
        val ready = store.isComplete
        return """
            window.__HT_ANDROID_APP__ = {
              platform: "android",
              physicalMemoryBytes: $mem,
              checkpointReady: $ready,
              checkpointUrl: "https://appassets.androidplatform.net/checkpoints/${CheckpointStore.FILENAME}",
              expectedBytes: ${CheckpointStore.EXPECTED_BYTES}
            };
        """.trimIndent()
    }

    private fun physicalMemoryBytes(): Long {
        val info = ActivityManager.MemoryInfo()
        (getSystemService(ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(info)
        return info.totalMem
    }

    private fun currentWebViewVersion(): String {
        return WebView.getCurrentWebViewPackage()?.versionName ?: "unknown"
    }

    private fun webViewMajor(version: String): Int {
        return version.substringBefore('.').toIntOrNull() ?: 0
    }

    private fun emit(payload: JSONObject) {
        val js = "window.dispatchEvent(new CustomEvent('ht-android-native', { detail: $payload }))"
        webView.post { webView.evaluateJavascript(js, null) }
    }

    inner class NativeBridge {
        @JavascriptInterface
        fun ensureCheckpoint() {
            store.ensureDownloaded { result ->
                result.fold(
                    onSuccess = {
                        emit(
                            JSONObject()
                                .put("type", "checkpointReady")
                                .put(
                                    "checkpointUrl",
                                    "https://appassets.androidplatform.net/checkpoints/${CheckpointStore.FILENAME}",
                                ),
                        )
                    },
                    onFailure = { err ->
                        emit(
                            JSONObject()
                                .put("type", "checkpointError")
                                .put("error", err.message ?: "checkpoint download failed"),
                        )
                    },
                )
            }
        }
    }
}
