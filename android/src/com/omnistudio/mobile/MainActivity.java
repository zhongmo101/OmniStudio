package com.omnistudio.mobile;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageInfo;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.provider.Settings;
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
    private static final int INSTALL_PERM_REQ = 1002;
    private WebView webView;
    private ValueCallback<Uri[]> fileCallback;
    private File pendingInstallApk;
    private SharedPreferences prefs;
    private final ExecutorService pool = Executors.newFixedThreadPool(4);

    private int getAppVersionCode() {
        try {
            PackageInfo pi = getPackageManager().getPackageInfo(getPackageName(), 0);
            if (Build.VERSION.SDK_INT >= 28) {
                return (int) pi.getLongVersionCode();
            }
            return pi.versionCode;
        } catch (Exception e) {
            return 8;
        }
    }

    private String getAppVersionName() {
        try {
            PackageInfo pi = getPackageManager().getPackageInfo(getPackageName(), 0);
            return pi.versionName != null ? pi.versionName : "3.5.0";
        } catch (Exception e) {
            return "3.5.0";
        }
    }

    private File getLiveHtmlFile() {
        return new File(getFilesDir(), "app_live.html");
    }

    private boolean isUsingLiveBundle() {
        File f = getLiveHtmlFile();
        return f.exists() && f.length() > 20000 && prefs.getInt("live_apk_code", 0) == getAppVersionCode();
    }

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
        webView.setWebViewClient(new WebViewClient() {
            @Override
            public void onReceivedError(WebView view, int errorCode, String description, String failingUrl) {
                if (failingUrl != null && failingUrl.contains("app_live.html")) {
                    getLiveHtmlFile().delete();
                    view.loadUrl("file:///android_asset/app.html");
                }
            }
        });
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

        if (isUsingLiveBundle()) {
            webView.loadUrl("file://" + getLiveHtmlFile().getAbsolutePath());
        } else {
            webView.loadUrl("file:///android_asset/app.html");
        }
    }

    private void launchApkInstaller(final File apkFile) {
        runOnUiThread(() -> {
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && !getPackageManager().canRequestPackageInstalls()) {
                    pendingInstallApk = apkFile;
                    Toast.makeText(MainActivity.this, "请开启「允许安装未知应用」，返回后自动继续安装", Toast.LENGTH_LONG).show();
                    Intent perm = new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:" + getPackageName()));
                    startActivityForResult(perm, INSTALL_PERM_REQ);
                    return;
                }
                Uri contentUri = Uri.parse("content://" + ApkFileProvider.AUTHORITY + "/" + apkFile.getName());
                Intent install = new Intent(Intent.ACTION_VIEW);
                install.setDataAndType(contentUri, "application/vnd.android.package-archive");
                install.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_NEW_TASK);
                startActivity(install);
            } catch (Exception e) {
                Toast.makeText(MainActivity.this, "调起安装器失败: " + e.getMessage(), Toast.LENGTH_LONG).show();
            }
        });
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
        } else if (req == INSTALL_PERM_REQ && pendingInstallApk != null) {
            File f = pendingInstallApk;
            pendingInstallApk = null;
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O || getPackageManager().canRequestPackageInstalls()) {
                launchApkInstaller(f);
            } else {
                Toast.makeText(this, "未授予安装权限，请稍后重试", Toast.LENGTH_SHORT).show();
            }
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
        public String getAppInfo() {
            try {
                JSONObject j = new JSONObject();
                j.put("platform", "android");
                j.put("versionName", getAppVersionName());
                j.put("versionCode", getAppVersionCode());
                boolean live = isUsingLiveBundle();
                j.put("usingLiveBundle", live);
                j.put("webHash", live ? prefs.getString("live_web_hash", "") : "");
                j.put("webVersion", live ? prefs.getString("live_web_version", "") : "");
                return j.toString();
            } catch (Exception e) {
                return "{\"platform\":\"android\",\"versionName\":\"3.5.0\",\"versionCode\":8}";
            }
        }

        @JavascriptInterface
        public String applyWebUpdate(String html, String webHash, String webVersion) {
            try {
                if (html == null || html.length() < 20000 || !html.contains("OmniStudio")) {
                    return "ERR:无效的界面更新包";
                }
                File tmp = new File(getFilesDir(), "app_live.html.tmp");
                File target = getLiveHtmlFile();
                try (FileOutputStream fos = new FileOutputStream(tmp)) {
                    fos.write(html.getBytes(StandardCharsets.UTF_8));
                    fos.flush();
                }
                if (target.exists()) target.delete();
                if (!tmp.renameTo(target)) {
                    return "ERR:写入更新文件失败";
                }
                prefs.edit()
                        .putString("live_web_hash", webHash != null ? webHash : "")
                        .putString("live_web_version", webVersion != null ? webVersion : "")
                        .putInt("live_apk_code", getAppVersionCode())
                        .apply();
                runOnUiThread(() -> {
                    Toast.makeText(MainActivity.this, "界面热更新完成，正在刷新...", Toast.LENGTH_SHORT).show();
                    if (webView != null) {
                        webView.loadUrl("file://" + target.getAbsolutePath());
                    }
                });
                return "OK";
            } catch (Exception e) {
                return "ERR:" + e.getMessage();
            }
        }

        @JavascriptInterface
        public void resetWebUpdate() {
            try {
                File f = getLiveHtmlFile();
                if (f.exists()) f.delete();
                prefs.edit().remove("live_web_hash").remove("live_web_version").remove("live_apk_code").apply();
                runOnUiThread(() -> {
                    Toast.makeText(MainActivity.this, "已恢复内置界面", Toast.LENGTH_SHORT).show();
                    if (webView != null) {
                        webView.loadUrl("file:///android_asset/app.html");
                    }
                });
            } catch (Exception ignored) {}
        }

        @JavascriptInterface
        public void downloadAndInstallApk(final String apkUrl, final String headersJson, final boolean ignoreSsl) {
            pool.execute(() -> {
                try {
                    evalJsOnUi("window.__omniApkProgress && window.__omniApkProgress(5, '正在连接服务器下载新版 APK...');");
                    URL url = new URL(apkUrl);
                    HttpURLConnection conn = (HttpURLConnection) url.openConnection();
                    if (ignoreSsl && conn instanceof HttpsURLConnection) {
                        HttpsURLConnection hc = (HttpsURLConnection) conn;
                        hc.setSSLSocketFactory(unsafeSslContext().getSocketFactory());
                        hc.setHostnameVerifier((h, s) -> true);
                    }
                    conn.setRequestMethod("GET");
                    conn.setConnectTimeout(20000);
                    conn.setReadTimeout(120000);
                    conn.setRequestProperty("User-Agent", "OmniStudio-Android/" + getAppVersionName());
                    if (headersJson != null && !headersJson.isEmpty()) {
                        JSONObject hj = new JSONObject(headersJson);
                        Iterator<String> it = hj.keys();
                        while (it.hasNext()) {
                            String k = it.next();
                            conn.setRequestProperty(k, hj.optString(k, ""));
                        }
                    }
                    int code = conn.getResponseCode();
                    if (code < 200 || code >= 300) {
                        conn.disconnect();
                        evalJsOnUi("window.__omniApkProgress && window.__omniApkProgress(-1, " + JSONObject.quote("下载失败 HTTP " + code) + ");");
                        return;
                    }
                    long total = conn.getContentLengthLong();
                    File dir = new File(getFilesDir(), "updates");
                    dir.mkdirs();
                    File tmp = new File(dir, "OmniStudio-update.apk.tmp");
                    File out = new File(dir, "OmniStudio-update.apk");
                    long downloaded = 0;
                    int lastPct = 5;
                    try (InputStream is = conn.getInputStream(); FileOutputStream fos = new FileOutputStream(tmp)) {
                        byte[] buf = new byte[16384];
                        int n;
                        while ((n = is.read(buf)) != -1) {
                            fos.write(buf, 0, n);
                            downloaded += n;
                            int pct = (total > 0) ? (int) Math.min(95, 5 + (downloaded * 90) / total) : 50;
                            if (pct >= lastPct + 4) {
                                lastPct = pct;
                                String kb = String.format("%.1f KB", downloaded / 1024.0);
                                evalJsOnUi("window.__omniApkProgress && window.__omniApkProgress(" + pct + ", " + JSONObject.quote("正在下载新版 APK (" + kb + ")...") + ");");
                            }
                        }
                        fos.flush();
                    }
                    conn.disconnect();

                    if (tmp.length() < 10000) {
                        tmp.delete();
                        evalJsOnUi("window.__omniApkProgress && window.__omniApkProgress(-1, '下载文件不完整');");
                        return;
                    }
                    if (out.exists()) out.delete();
                    if (!tmp.renameTo(out)) {
                        evalJsOnUi("window.__omniApkProgress && window.__omniApkProgress(-1, '保存安装包失败');");
                        return;
                    }
                    evalJsOnUi("window.__omniApkProgress && window.__omniApkProgress(100, '下载完成，正在调起系统安装器...');");
                    launchApkInstaller(out);
                } catch (Exception e) {
                    evalJsOnUi("window.__omniApkProgress && window.__omniApkProgress(-1, " + JSONObject.quote("下载异常: " + e.getMessage()) + ");");
                }
            });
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
