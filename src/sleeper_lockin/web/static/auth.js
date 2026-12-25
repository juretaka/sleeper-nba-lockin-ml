/* Optional Google Sign-In & synced preferences client (loaded dynamically only when enabled). */
(function () {
  "use strict";

  const FIREBASE_SDK_VERSION = "11.10.0";
  const ALLOWED_SIM_WORLDS = [600, 1500, 3000, 5000, 10000];
  const POPUP_FALLBACK_CODES = new Set([
    "auth/popup-blocked",
    "auth/popup-closed-by-user",
    "auth/cancelled-popup-request",
    "auth/unauthorized-domain",
  ]);

  let _enabled = false;
  let _config = null;
  let _app = null;
  let _auth = null;
  let _db = null;
  let _fbAuth = null;
  let _fbFs = null;
  let _user = null;
  let _initialized = false;
  let _initPromise = null;
  let _listeners = [];
  let _hasCreatedPrefs = false;

  function _notify(user, meta = {}) {
    for (const fn of _listeners) {
      try {
        fn(user, meta);
      } catch (_) {
        // isolate subscriber errors
      }
    }
  }

  function _handleFirestoreError(error, operationType, path) {
    const u = _auth && _auth.currentUser ? _auth.currentUser : null;
    const errInfo = {
      error: error instanceof Error ? error.message : String(error),
      operationType,
      path,
      authInfo: {
        userId: u ? u.uid : null,
        email: u ? u.email : null,
        emailVerified: u ? u.emailVerified : null,
        isAnonymous: u ? u.isAnonymous : null,
        tenantId: u ? u.tenantId : null,
        providerInfo: u && Array.isArray(u.providerData)
          ? u.providerData.map((p) => ({ providerId: p.providerId || null, email: p.email || null }))
          : [],
      },
    };
    console.error("Sync Error:", JSON.stringify(errInfo));
    throw new Error(JSON.stringify(errInfo));
  }

  function _standaloneUrl() {
    try {
      const u = new URL(window.location.href);
      if (u.hostname === "127.0.0.1") u.hostname = "localhost";
      return u.toString();
    } catch (_) {
      return window.location.href;
    }
  }

  function _makeTimeoutSignal(ms) {
    if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
      return { signal: AbortSignal.timeout(ms), cleanup: () => {} };
    }
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(Object.assign(new Error("Request timed out"), { name: "TimeoutError" })), ms);
    return { signal: ctrl.signal, cleanup: () => clearTimeout(timer) };
  }

  async function _waitForVisibleAndDelay(delayMs) {
    if (typeof document !== "undefined" && document.visibilityState === "hidden") {
      await new Promise((resolve) => {
        const onVis = () => {
          if (document.visibilityState === "visible") {
            document.removeEventListener("visibilitychange", onVis);
            resolve();
          }
        };
        document.addEventListener("visibilitychange", onVis);
      });
    }
    if (delayMs > 0) {
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }

  async function _fetchAuthConfigWithRetry() {
    const backoffs = [1500, 3000];
    const maxAttempts = backoffs.length + 1;
    let lastErr = null;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      const { signal, cleanup } = _makeTimeoutSignal(15000);
      try {
        const res = await fetch("/api/auth/config", { cache: "no-store", signal });
        if (res.ok) return await res.json();
        if (res.status === 429 || res.status >= 500) {
          lastErr = new Error(`HTTP ${res.status}`);
        } else {
          return null;
        }
      } catch (err) {
        const isAbort = err && (err.name === "TimeoutError" || err.name === "AbortError");
        const isNet = err instanceof TypeError || /failed to fetch|networkerror|load failed/i.test(String(err && err.message || err));
        if (!isAbort && !isNet) throw err;
        lastErr = err;
      } finally {
        cleanup();
      }
      if (attempt < backoffs.length) {
        await _waitForVisibleAndDelay(backoffs[attempt]);
      }
    }
    if (lastErr) console.warn("Auth config retry exhausted:", lastErr);
    return null;
  }

  async function _doInit() {
    if (window.LOCKIN_STATIC_MODE) {
      _initialized = true;
      return false;
    }
    try {
      const payload = await _fetchAuthConfigWithRetry();
      if (!payload || !payload.enabled || !payload.firebaseConfig) {
        _initialized = true;
        return false;
      }
      _config = payload.firebaseConfig;
      _enabled = true;

      const base = `https://www.gstatic.com/firebasejs/${FIREBASE_SDK_VERSION}`;
      const [fbApp, fbAuth, fbFs] = await Promise.all([
        import(`${base}/firebase-app.js`),
        import(`${base}/firebase-auth.js`),
        import(`${base}/firebase-firestore.js`),
      ]);
      _fbAuth = fbAuth;
      _fbFs = fbFs;
      _app = fbApp.initializeApp(_config);
      _auth = fbAuth.getAuth(_app);
      _db = _config.firestoreDatabaseId
        ? fbFs.getFirestore(_app, _config.firestoreDatabaseId)
        : fbFs.getFirestore(_app);

      await new Promise((resolve) => {
        let settled = false;
        fbAuth.onAuthStateChanged(_auth, (user) => {
          const prevUid = _user ? _user.uid : null;
          _user = user || null;
          const nextUid = _user ? _user.uid : null;
          if (!_user) {
            _hasCreatedPrefs = false;
          }
          if (!settled) {
            settled = true;
            _initialized = true;
            _notify(_user, { initial: true, changed: false });
            resolve();
          } else if (prevUid !== nextUid) {
            _notify(_user, { initial: false, changed: true });
          }
        });
      });
      return true;
    } catch (err) {
      console.warn("Google Sign-In initialization skipped:", err);
      _enabled = false;
      _initialized = true;
      return false;
    }
  }

  function init() {
    if (_initialized) return Promise.resolve(_enabled);
    if (!_initPromise) _initPromise = _doInit();
    return _initPromise;
  }

  function isEnabled() {
    return _enabled;
  }

  function isSignedIn() {
    return Boolean(_enabled && _user);
  }

  function getUser() {
    return _user
      ? {
          uid: _user.uid,
          email: _user.email || "",
          displayName: _user.displayName || "",
          photoURL: _user.photoURL || "",
        }
      : null;
  }

  async function getAuthHeaders() {
    if (!_enabled || !_auth || !_auth.currentUser) return {};
    try {
      const token = await _auth.currentUser.getIdToken();
      return token ? { Authorization: `Bearer ${token}` } : {};
    } catch (_) {
      return {};
    }
  }

  function onChange(fn) {
    if (typeof fn !== "function") return () => {};
    _listeners.push(fn);
    return () => {
      _listeners = _listeners.filter((x) => x !== fn);
    };
  }

  async function signIn() {
    if (!_enabled || !_auth || !_fbAuth) {
      return { ok: true, skipped: true };
    }
    const standalone = _standaloneUrl();
    if (window.location.hostname === "127.0.0.1") {
      window.location.replace(standalone);
      return { ok: false, redirecting: true, openInBrowserUrl: standalone, message: "Redirecting to localhost to complete Google Sign-In..." };
    }
    if (window.self !== window.top) {
      return {
        ok: false,
        openInBrowserUrl: standalone,
        message: "Sign-in popups are blocked inside embedded previews.",
      };
    }
    try {
      const provider = new _fbAuth.GoogleAuthProvider();
      const cred = await _fbAuth.signInWithPopup(_auth, provider);
      _user = cred.user || _auth.currentUser || null;
      return { ok: Boolean(_user), user: getUser() };
    } catch (err) {
      const code = err && err.code ? String(err.code) : "";
      if (POPUP_FALLBACK_CODES.has(code)) {
        return {
          ok: false,
          code,
          openInBrowserUrl: standalone,
          message: code === "auth/unauthorized-domain"
            ? "This address is not yet authorized for Google Sign-In. Wait a moment and reload, or open the main app link."
            : "Google Sign-In popup was blocked or closed. Open this page in a browser tab to sign in.",
        };
      }
      return {
        ok: false,
        code,
        message: (err && err.message) ? String(err.message) : "Unable to sign in with Google.",
      };
    }
  }

  async function signOut() {
    if (!_enabled || !_auth || !_fbAuth) return;
    await _fbAuth.signOut(_auth);
    _user = null;
    _hasCreatedPrefs = false;
  }

  async function ensureSignedIn() {
    if (!_enabled || isSignedIn()) return { ok: true };
    return signIn();
  }

  async function loadUserPrefs() {
    if (!_enabled || !_db || !_fbFs || !_auth || !_auth.currentUser) return null;
    const uid = _auth.currentUser.uid;
    const path = `user_prefs/${uid}`;
    try {
      const ref = _fbFs.doc(_db, "user_prefs", uid);
      const snap = await _fbFs.getDoc(ref);
      if (!snap.exists()) {
        _hasCreatedPrefs = false;
        return null;
      }
      _hasCreatedPrefs = true;
      const data = snap.data() || {};
      return {
        leagueId: typeof data.leagueId === "string" ? data.leagueId : "",
        username: typeof data.username === "string" ? data.username : "",
        simWorlds: ALLOWED_SIM_WORLDS.includes(Number(data.simWorlds)) ? Number(data.simWorlds) : 1500,
      };
    } catch (err) {
      _handleFirestoreError(err, "get", path);
      return null;
    }
  }

  async function saveUserPrefs({ leagueId, username, simWorlds }) {
    if (!_enabled || !_db || !_fbFs || !_auth || !_auth.currentUser) return false;
    const uid = _auth.currentUser.uid;
    const path = `user_prefs/${uid}`;
    const cleanLeague = String(leagueId || "").trim().slice(0, 64);
    const cleanUser = String(username || "").trim().slice(0, 64);
    const parsedWorlds = Number(simWorlds);
    const cleanWorlds = ALLOWED_SIM_WORLDS.includes(parsedWorlds) ? parsedWorlds : 1500;
    try {
      const ref = _fbFs.doc(_db, "user_prefs", uid);
      if (!_hasCreatedPrefs) {
        const existing = await _fbFs.getDoc(ref);
        _hasCreatedPrefs = existing.exists();
      }
      const nowTs = _fbFs.serverTimestamp();
      if (_hasCreatedPrefs) {
        await _fbFs.updateDoc(ref, {
          leagueId: cleanLeague,
          username: cleanUser,
          simWorlds: cleanWorlds,
          updatedAt: nowTs,
        });
      } else {
        await _fbFs.setDoc(ref, {
          ownerId: uid,
          leagueId: cleanLeague,
          username: cleanUser,
          simWorlds: cleanWorlds,
          createdAt: nowTs,
          updatedAt: nowTs,
        });
        _hasCreatedPrefs = true;
      }
      return true;
    } catch (err) {
      _handleFirestoreError(err, _hasCreatedPrefs ? "update" : "create", path);
      return false;
    }
  }

  window.LockInAuth = {
    init,
    isEnabled,
    isSignedIn,
    getUser,
    getAuthHeaders,
    onChange,
    signIn,
    signOut,
    ensureSignedIn,
    loadUserPrefs,
    saveUserPrefs,
    getStandaloneUrl: _standaloneUrl,
  };
})();
