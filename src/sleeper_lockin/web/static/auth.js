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
  let _createdSimWeeks = new Set();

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
          if (!_user || prevUid !== nextUid) {
            _hasCreatedPrefs = false;
            _createdSimWeeks.clear();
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

  async function getAuthHeaders(forceRefresh = false) {
    if (!_initialized && _initPromise) {
      try {
        await _initPromise;
      } catch (_) {
        // continue to state check below
      }
    }
    const curUser = (_auth && _auth.currentUser) || _user;
    if (!_enabled || !curUser || typeof curUser.getIdToken !== "function") return {};
    try {
      const token = await curUser.getIdToken(Boolean(forceRefresh));
      return token ? { Authorization: `Bearer ${token}` } : {};
    } catch (err) {
      console.warn("[LockInAuth] getIdToken failed", {
        forceRefresh: Boolean(forceRefresh),
        code: err && err.code ? String(err.code) : null,
        message: err && err.message ? String(err.message) : String(err),
      });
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
    _createdSimWeeks.clear();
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
        sleeperUsername: typeof data.sleeperUsername === "string" ? data.sleeperUsername : "",
        simWorlds: ALLOWED_SIM_WORLDS.includes(Number(data.simWorlds)) ? Number(data.simWorlds) : 1500,
      };
    } catch (err) {
      _handleFirestoreError(err, "get", path);
      return null;
    }
  }

  const _writeQueues = new Map();

  function _enqueueWrite(path, fn) {
    const prev = _writeQueues.get(path) || Promise.resolve();
    const next = prev.catch(() => {}).then(fn);
    _writeQueues.set(path, next);
    next.finally(() => {
      if (_writeQueues.get(path) === next) _writeQueues.delete(path);
    });
    return next;
  }

  function _isNotFoundError(err) {
    const code = String((err && err.code) || "").toLowerCase();
    return code === "not-found" || code.endsWith("/not-found");
  }

  function _clipChars(val, maxChars) {
    return Array.from(String(val || "").trim()).slice(0, maxChars).join("");
  }

  function _isSameUser(uid) {
    return Boolean(_auth && _auth.currentUser && _auth.currentUser.uid === uid);
  }

  async function saveUserPrefs({ leagueId, username, simWorlds, sleeperUsername }) {
    if (!_enabled || !_db || !_fbFs || !_auth || !_auth.currentUser) return false;
    const uid = _auth.currentUser.uid;
    const path = `user_prefs/${uid}`;
    const rawLeague = _clipChars(leagueId, 64);
    const cleanLeague = /^[A-Za-z0-9-]+$/.test(rawLeague) ? rawLeague : "";
    const cleanUser = _clipChars(username, 64);
    const cleanHandle = _clipChars(sleeperUsername, 64);
    const parsedWorlds = Number(simWorlds);
    const cleanWorlds = ALLOWED_SIM_WORLDS.includes(parsedWorlds) ? parsedWorlds : 1500;
    return _enqueueWrite(path, async () => {
      let op = _hasCreatedPrefs ? "update" : "create";
      try {
        const ref = _fbFs.doc(_db, "user_prefs", uid);
        if (!_hasCreatedPrefs) {
          op = "get";
          const existing = await _fbFs.getDoc(ref);
          if (_isSameUser(uid)) _hasCreatedPrefs = existing.exists();
        }
        const nowTs = _fbFs.serverTimestamp();
        const writeCreate = async () => {
          op = "create";
          await _fbFs.setDoc(ref, {
            ownerId: uid,
            leagueId: cleanLeague,
            username: cleanUser,
            sleeperUsername: cleanHandle,
            simWorlds: cleanWorlds,
            createdAt: nowTs,
            updatedAt: nowTs,
          });
          if (_isSameUser(uid)) _hasCreatedPrefs = true;
        };
        if (_hasCreatedPrefs && _isSameUser(uid)) {
          try {
            op = "update";
            await _fbFs.updateDoc(ref, {
              leagueId: cleanLeague,
              username: cleanUser,
              sleeperUsername: cleanHandle,
              simWorlds: cleanWorlds,
              updatedAt: nowTs,
            });
          } catch (updErr) {
            if (!_isNotFoundError(updErr)) throw updErr;
            if (_isSameUser(uid)) _hasCreatedPrefs = false;
            await writeCreate();
          }
        } else {
          await writeCreate();
        }
        return true;
      } catch (err) {
        _handleFirestoreError(err, op, path);
        return false;
      }
    });
  }

  function _normalizeSimScope(scope) {
    if (!scope) return null;
    const cleanLeague = _clipChars(scope.leagueId, 64);
    const cleanSeason = _clipChars(scope.season, 16);
    const weekInt = Math.round(Number(scope.week));
    const rosterInt = Math.round(Number(scope.rosterId));
    const rosterUser = _clipChars(scope.rosterUser, 64);
    if (!cleanLeague || !/^[A-Za-z0-9-]+$/.test(cleanLeague)) return null;
    if (!cleanSeason || !/^[0-9]{4}(-[0-9]{2,4})?$/.test(cleanSeason)) return null;
    if (!Number.isInteger(weekInt) || weekInt < 1 || weekInt > 30) return null;
    if (!Number.isInteger(rosterInt) || rosterInt < 1 || rosterInt > 64) return null;
    const weekKey = `${cleanLeague}_${cleanSeason}_${weekInt}_${rosterInt}`;
    return { cleanLeague, cleanSeason, weekInt, rosterInt, rosterUser, weekKey };
  }

  async function loadSimScenarios(scope) {
    if (!_enabled || !_db || !_fbFs || !_auth || !_auth.currentUser) return [];
    const norm = _normalizeSimScope(scope);
    if (!norm) return [];
    const uid = _auth.currentUser.uid;
    const path = `user_prefs/${uid}/sim_weeks/${norm.weekKey}`;
    try {
      const ref = _fbFs.doc(_db, "user_prefs", uid, "sim_weeks", norm.weekKey);
      const snap = await _fbFs.getDoc(ref);
      if (!snap.exists()) {
        if (_isSameUser(uid)) _createdSimWeeks.delete(norm.weekKey);
        return [];
      }
      if (_isSameUser(uid)) _createdSimWeeks.add(norm.weekKey);
      const data = snap.data() || {};
      const rawJson = typeof data.scenariosJson === "string" ? data.scenariosJson : "[]";
      const parsed = JSON.parse(rawJson);
      if (!Array.isArray(parsed)) return [];
      return parsed.filter((item) => item && typeof item === "object" && item.draft && item.summary).slice(0, 8);
    } catch (err) {
      if (err instanceof SyntaxError) return [];
      _handleFirestoreError(err, "get", path);
      return [];
    }
  }

  async function saveSimScenarios(scope, scenarios) {
    if (!_enabled || !_db || !_fbFs || !_auth || !_auth.currentUser) return false;
    const norm = _normalizeSimScope(scope);
    if (!norm) return false;
    const uid = _auth.currentUser.uid;
    const path = `user_prefs/${uid}/sim_weeks/${norm.weekKey}`;
    const list = Array.isArray(scenarios)
      ? scenarios.filter((item) => item && typeof item === "object" && item.draft && item.summary).slice(-8)
      : [];
    const hadValidInput = list.length > 0;
    const encoder = typeof TextEncoder === "function" ? new TextEncoder() : null;
    while (list.length > 0) {
      const cand = JSON.stringify(list);
      const byteLen = encoder ? encoder.encode(cand).length : cand.length * 3;
      if (byteLen <= 32000) break;
      list.shift();
    }
    if (hadValidInput && list.length === 0) {
      console.warn("Skipped saving What-If scenarios: single entry exceeds 32 KB limit.");
      return false;
    }
    return _enqueueWrite(path, async () => {
      let op = _createdSimWeeks.has(norm.weekKey) ? "update" : "create";
      try {
        const ref = _fbFs.doc(_db, "user_prefs", uid, "sim_weeks", norm.weekKey);
        if (list.length === 0) {
          op = "delete";
          await _fbFs.deleteDoc(ref);
          if (_isSameUser(uid)) _createdSimWeeks.delete(norm.weekKey);
          return true;
        }
        const scenariosJson = JSON.stringify(list);
        if (!_createdSimWeeks.has(norm.weekKey)) {
          op = "get";
          const existing = await _fbFs.getDoc(ref);
          if (existing.exists() && _isSameUser(uid)) _createdSimWeeks.add(norm.weekKey);
        }
        const nowTs = _fbFs.serverTimestamp();
        const writeCreate = async () => {
          op = "create";
          await _fbFs.setDoc(ref, {
            ownerId: uid,
            leagueId: norm.cleanLeague,
            season: norm.cleanSeason,
            week: norm.weekInt,
            rosterId: norm.rosterInt,
            rosterUser: norm.rosterUser,
            scenarioCount: list.length,
            scenariosJson,
            createdAt: nowTs,
            updatedAt: nowTs,
          });
          if (_isSameUser(uid)) _createdSimWeeks.add(norm.weekKey);
        };
        if (_createdSimWeeks.has(norm.weekKey) && _isSameUser(uid)) {
          try {
            op = "update";
            await _fbFs.updateDoc(ref, {
              rosterUser: norm.rosterUser,
              scenarioCount: list.length,
              scenariosJson,
              updatedAt: nowTs,
            });
          } catch (updErr) {
            if (!_isNotFoundError(updErr)) throw updErr;
            if (_isSameUser(uid)) _createdSimWeeks.delete(norm.weekKey);
            await writeCreate();
          }
        } else {
          await writeCreate();
        }
        return true;
      } catch (err) {
        _handleFirestoreError(err, op, path);
        return false;
      }
    });
  }

  async function clearSimScenarios(scope) {
    if (!_enabled || !_db || !_fbFs || !_auth || !_auth.currentUser) return false;
    const norm = _normalizeSimScope(scope);
    if (!norm) return false;
    const uid = _auth.currentUser.uid;
    const path = `user_prefs/${uid}/sim_weeks/${norm.weekKey}`;
    return _enqueueWrite(path, async () => {
      try {
        const ref = _fbFs.doc(_db, "user_prefs", uid, "sim_weeks", norm.weekKey);
        await _fbFs.deleteDoc(ref);
        if (_isSameUser(uid)) _createdSimWeeks.delete(norm.weekKey);
        return true;
      } catch (err) {
        _handleFirestoreError(err, "delete", path);
        return false;
      }
    });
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
    loadSimScenarios,
    saveSimScenarios,
    clearSimScenarios,
    getStandaloneUrl: _standaloneUrl,
  };
})();
