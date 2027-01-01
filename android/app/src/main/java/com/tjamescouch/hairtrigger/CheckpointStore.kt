package com.tjamescouch.hairtrigger

import android.content.Context
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executors

/**
 * Downloads the Hair Trigger Lily 85M checkpoint into app files.
 * The APK does not ship the 338 MB file. A partial download is kept and resumed with a Range request.
 */
class CheckpointStore(context: Context) {
    companion object {
        const val FILENAME = "hair_trigger_lily_85m.npz"
        const val EXPECTED_BYTES = 338_357_786L
        const val REMOTE_URL =
            "https://huggingface.co/tjamescouch/hair-trigger-lily-85m/resolve/b54091a6f4725bee4a8a9fb111c88f5ba36a9f14/hair_trigger_lily_85m.npz"
    }

    private val dir = File(context.filesDir, "checkpoints").also { it.mkdirs() }
    private val executor = Executors.newSingleThreadExecutor()
    private val lock = Any()
    private var running = false
    private val waiters = mutableListOf<(Result<File>) -> Unit>()

    var onProgress: ((received: Long, total: Long, resumed: Boolean) -> Unit)? = null

    val finalFile: File get() = File(dir, FILENAME)
    val partialFile: File get() = File(dir, "$FILENAME.partial")
    val directory: File get() = dir

    val isComplete: Boolean
        get() = finalFile.isFile && finalFile.length() == EXPECTED_BYTES

    fun ensureDownloaded(callback: (Result<File>) -> Unit) {
        executor.execute {
            synchronized(lock) {
                if (isComplete) {
                    callback(Result.success(finalFile))
                    return@execute
                }
                waiters.add(callback)
                if (running) return@execute
                running = true
            }
            val result = runCatching { downloadLocked() }
            val pending: List<(Result<File>) -> Unit>
            synchronized(lock) {
                pending = waiters.toList()
                waiters.clear()
                running = false
            }
            pending.forEach { it(result) }
        }
    }

    private fun downloadLocked(): File {
        var existing = if (partialFile.isFile) partialFile.length() else 0L
        var resumed = existing > 0L
        onProgress?.invoke(existing, EXPECTED_BYTES, resumed)

        val conn = (URL(REMOTE_URL).openConnection() as HttpURLConnection).apply {
            instanceFollowRedirects = true
            connectTimeout = 60_000
            readTimeout = 60_000
            if (existing > 0L) setRequestProperty("Range", "bytes=$existing-")
        }
        try {
            val code = conn.responseCode
            if (code == 200 && existing > 0L) {
                partialFile.delete()
                existing = 0L
                resumed = false
            } else if (code != 200 && code != 206) {
                throw IllegalStateException("HTTP $code fetching the HT checkpoint")
            }
            FileOutputStream(partialFile, existing > 0L).use { out ->
                conn.inputStream.use { input ->
                    val buf = ByteArray(64 * 1024)
                    var received = existing
                    while (true) {
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        received += n
                        onProgress?.invoke(received, EXPECTED_BYTES, resumed)
                    }
                }
            }
        } finally {
            conn.disconnect()
        }

        val size = partialFile.length()
        if (size != EXPECTED_BYTES) {
            throw IllegalStateException("checkpoint is $size bytes, expected $EXPECTED_BYTES")
        }
        if (finalFile.exists()) finalFile.delete()
        if (!partialFile.renameTo(finalFile)) {
            throw IllegalStateException("could not move the finished checkpoint into place")
        }
        return finalFile
    }
}
