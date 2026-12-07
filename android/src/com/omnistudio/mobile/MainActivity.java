package com.omnistudio.mobile;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Base64;
import android.view.View;
import android.view.Window;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.SecureRandom;
import java.security.cert.X509Certificate;
import java.util.Iterator;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import javax.net.ssl.HostnameVerifier;
import javax.net.ssl.HttpsURLConnection;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLSession;
import javax.net.ssl.TrustManager;
import javax.net.ssl.X509TrustManager;

public class MainActivity extends Activity {
    private static final int FILE_CHOOSER_REQ = 1001;
    private WebView webView;
    private ValueCallback<Uri[]> fileCallback;
    private SharedPreferences prefs;
    private final ExecutorService pool = Executors.newFixedThreadPool(4);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences("omnistudio_prefs", Context.MODE_PRIVATE);

        webView = new WebView(this);
        webView.setBackgroundColor(0xFFF6F5F1);
        setContentView(webView);

        WebSettings s = webView.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(true);
        s.setAllowContentAccess(true);
        s.setDatabaseEnabled(true);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);
        s.setCacheMode(WebSettings.LOAD_DEFAULT);

        webView.addJavascriptInterface(new OmniBridge(), "OmniAndroid");
        webView.setWebViewClient(new WebViewClient());
        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> cb, FileChooserParams params) {
                if (fileCallback != null) {
                    fileCallback.onReceiveValue(null);
                }
                fileCallback = cb;
                Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
                intent.addCategory(Intent.CATEGORY_OPENABLE);
                intent.setType("image/*");
                try {
                    startActivityForResult(Intent.createChooser(intent, "选择图片"), FILE_CHOOSER_REQ);
                } catch (Exception e) {
                    fileCallback = null;
                    return false;
                }
                return true;
            }
        });

        webView.loadUrl("file:///android_asset/app.html");
    }

    @Override
    protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (req == FILE_CHOOSER_REQ && fileCallback != null) {
            Uri[] uris = null;
            if (res == Activity.RESULT_OK && data != null && data.getData() != null) {
                uris = new Uri[]{data.getData()};
            }
            fileCallback.onReceiveValue(uris);
            fileCallback = null;
        }
    }

    @Override
    public void onBackPressed() {
        if (webView != null) {
            webView.evaluateJavascript("(window.__omniBack && window.__omniBack()) ? 'handled' : 'exit'", val -> {
                if (val == null || !val.contains("handled")) {
                    finish();
                }
            });
        } else {
            super.onBackPressed();
        }
    }

    private static SSLContext unsafeSslContext() throws Exception {
        TrustManager[] tm = new TrustManager[]{new X509TrustManager() {
            public X509Certificate[] getAcceptedIssuers() { return new X509Certificate[0]; }
            public void checkClientTrusted(X509Certificate[] c, String a) {}
            public void checkServerTrusted(X509Certificate[] c, String a) {}
        }};
        SSLContext sc = SSLContext.getInstance("TLS");
        sc.init(null, tm, new SecureRandom());
        return sc;
    }

    private void evalJsOnUi(final String js) {
        runOnUiThread(() -> {
            if (webView != null) {
                webView.evaluateJavascript(js, null);
            }
        });
    }

    public class OmniBridge {
        @JavascriptInterface
        public String loadPref(String key) {
            return prefs.getString(key, "");
        }

        @JavascriptInterface
        public void savePref(String key, String value) {
            prefs.edit().putString(key, value).apply();
        }

        @JavascriptInterface
        public void toast(final String msg) {
            runOnUiThread(() -> Toast.makeText(MainActivity.this, msg, Toast.LENGTH_SHORT).show());
        }

        @JavascriptInterface
        public void copyText(final String text) {
            runOnUiThread(() -> {
                ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                if (cm != null) {
                    cm.setPrimaryClip(ClipData.newPlainText("OmniStudio", text));
                    Toast.makeText(MainActivity.this, "已复制到剪贴板", Toast.LENGTH_SHORT).show();
                }
            });
        }

        @JavascriptInterface
        public void setSystemBarTheme(final boolean dark) {
            runOnUiThread(() -> {
                try {
                    Window w = getWindow();
                    w.setStatusBarColor(dark ? 0xFF141413 : 0xFFF6F5F1);
                    w.setNavigationBarColor(dark ? 0xFF1A1A18 : 0xFFFFFFFF);
                    if (webView != null) {
                        webView.setBackgroundColor(dark ? 0xFF141413 : 0xFFF6F5F1);
                    }
                    View decor = w.getDecorView();
                    int flags = decor.getSystemUiVisibility();
                    if (dark) {
                        flags &= ~View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR;
                    } else {
                        flags |= View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR;
                    }
                    decor.setSystemUiVisibility(flags);
                } catch (Exception ignored) {}
            });
        }

        @JavascriptInterface
        public String getDeviceInfo() {
            return Build.MANUFACTURER + " " + Build.MODEL + " (Android " + Build.VERSION.RELEASE + ")";
        }

        @JavascriptInterface
        public String saveImageBase64(String b64, String filename) {
            try {
                if (b64.contains(",")) {
                    b64 = b64.substring(b64.indexOf(",") + 1);
                }
                byte[] bytes = Base64.decode(b64, Base64.DEFAULT);
                String name = (filename == null || filename.isEmpty())
                        ? ("OmniStudio_" + System.currentTimeMillis() + ".png") : filename;
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    ContentValues cv = new ContentValues();
                    cv.put(MediaStore.Images.Media.DISPLAY_NAME, name);
                    cv.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
                    cv.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/OmniStudio");
                    Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
                    if (uri == null) return "ERR: MediaStore insert failed";
                    try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                        os.write(bytes);
                    }
                    toast("已保存到相册 Pictures/OmniStudio/" + name);
                    return "OK:" + name;
                } else {
                    File dir = new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "OmniStudio");
                    dir.mkdirs();
                    File out = new File(dir, name);
                    try (FileOutputStream fos = new FileOutputStream(out)) {
                        fos.write(bytes);
                    }
                    toast("已保存: " + out.getAbsolutePath());
                    return "OK:" + out.getAbsolutePath();
                }
            } catch (Exception e) {
                toast("保存失败: " + e.getMessage());
                return "ERR:" + e.getMessage();
            }
        }

        @JavascriptInterface
        public void httpAsync(final String reqId, final String method, final String urlStr,
                              final String headersJson, final String body, final int timeoutMs,
                              final boolean ignoreSsl, final boolean binaryBase64) {
            pool.execute(() -> {
                int code = -1;
                String respText = "";
                try {
                    URL url = new URL(urlStr);
                    HttpURLConnection conn = (HttpURLConnection) url.openConnection();
                    if (ignoreSsl && conn instanceof HttpsURLConnection) {
                        HttpsURLConnection hc = (HttpsURLConnection) conn;
                        hc.setSSLSocketFactory(unsafeSslContext().getSocketFactory());
                        hc.setHostnameVerifier(new HostnameVerifier() {
                            public boolean verify(String h, SSLSession s) { return true; }
                        });
                    }
                    conn.setRequestMethod(method);
                    conn.setConnectTimeout(Math.min(timeoutMs, 20000));
                    conn.setReadTimeout(timeoutMs);
                    conn.setRequestProperty("User-Agent", "OmniStudio-Android/3.0");

                    if (headersJson != null && !headersJson.isEmpty()) {
                        JSONObject hj = new JSONObject(headersJson);
                        Iterator<String> it = hj.keys();
                        while (it.hasNext()) {
                            String k = it.next();
                            conn.setRequestProperty(k, hj.optString(k, ""));
                        }
                    }

                    if (body != null && !body.isEmpty() && !"GET".equalsIgnoreCase(method)) {
                        conn.setDoOutput(true);
                        byte[] out = body.getBytes(StandardCharsets.UTF_8);
                        try (OutputStream os = conn.getOutputStream()) {
                            os.write(out);
                        }
                    }

                    code = conn.getResponseCode();
                    InputStream is = (code >= 200 && code < 400) ? conn.getInputStream() : conn.getErrorStream();
                    ByteArrayOutputStream baos = new ByteArrayOutputStream();
                    if (is != null) {
                        byte[] buf = new byte[8192];
                        int n;
                        while ((n = is.read(buf)) != -1) {
                            baos.write(buf, 0, n);
                        }
                        is.close();
                    }
                    if (binaryBase64 && code >= 200 && code < 300) {
                        respText = Base64.encodeToString(baos.toByteArray(), Base64.NO_WRAP);
                    } else {
                        respText = baos.toString("UTF-8");
                    }
                    conn.disconnect();
                } catch (Exception e) {
                    code = 0;
                    respText = e.getClass().getSimpleName() + ": " + e.getMessage();
                }

                final int fCode = code;
                final String fPayload = JSONObject.quote(respText);
                evalJsOnUi("window.__omniHttpDone(" + JSONObject.quote(reqId) + "," + fCode + "," + fPayload + ");");
            });
        }
    }
}
