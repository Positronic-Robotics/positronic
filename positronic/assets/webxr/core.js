// Shared WebXR bootstrap and WebSocket utilities for the headset and phone frontends
// Provides XR setup, session lifecycle, render loop, and message sending.

import { SESSION_MODE } from '/session-mode.js';
import { WebXRButton } from '/webxr-button.js';

// The field of the pairing key in the fragment of the page URL and in the query of `/ws` and `/input`
// (`PAIRING_FIELD` of `positronic/drivers/webxr.py`)
const PAIRING_FIELD = 'key';
const PAIRING_STORAGE_KEY = 'webxr_pairing_key';
// The close code of `/ws` for a client with no pairing key or a wrong one (`NOT_PAIRED_CODE` of
// `positronic/drivers/webxr.py`)
const NOT_PAIRED_CODE = 1008;
const PHONE_BUSY_CODE = 4001;

// Move the pairing key in the fragment of the page URL to the local storage, and return it, or ''. A reload of a URL
// that keeps an old key would store the old key over a newer one. A key that the page cannot store stays in the URL.
function takeFragmentKey() {
  const fragment = new URLSearchParams(window.location.hash.slice(1));
  const key = fragment.get(PAIRING_FIELD) || '';
  if (!key) return '';
  try {
    localStorage.setItem(PAIRING_STORAGE_KEY, key);
  } catch (error) {
    console.error('Cannot store the pairing key:', error);
    return key;
  }
  fragment.delete(PAIRING_FIELD);
  const hash = fragment.toString();
  history.replaceState(history.state, '', `${window.location.pathname}${window.location.search}${hash && `#${hash}`}`);
  return key;
}

function storedKey() {
  try {
    return localStorage.getItem(PAIRING_STORAGE_KEY) || '';
  } catch (error) {
    console.error('Cannot read the stored pairing key:', error);
    return '';
  }
}

// The key that the page sends: the key in the fragment of the page URL, else the stored key. `startXRApp` replaces it
// while the page is not paired.
let pairingKey = null;

// The newest key that the page has: the key in the fragment of the page URL, else the stored key, or ''
function newestKey() {
  return takeFragmentKey() || storedKey();
}

// `route` with the pairing key in its query
export function withPairingKey(route) {
  pairingKey ??= newestKey();
  return `${route}?${PAIRING_FIELD}=${encodeURIComponent(pairingKey)}`;
}

// Show or remove the line that says that the page is not paired
function showNotPaired(shown) {
  const line = document.getElementById('not-paired');
  if (!shown) {
    line?.remove();
    return;
  }
  if (line) return;
  const added = document.createElement('p');
  added.id = 'not-paired';
  added.textContent = 'This page is not paired. Open the address that the WebXR server prints, with its key.';
  document.querySelector('header')?.appendChild(added);
}

// One controller in a controller message: its position, its wxyz orientation, the value of each button and the number
// of presses of each button since the page loaded, with the prompt visible at its last press.
export function controllerSample(position, orientation, buttons, presses, pressViews, heldMs) {
  return { position, orientation, buttons, presses, press_views: pressViews, held_ms: heldMs };
}

// The field of a message on `/ws` that carries a WebRTC setup message of the video, from the page or to it
// (`positronic.drivers.webxr`)
const SIGNAL = 'webrtc';
// The type of the setup message that gives the ICE servers, which the service sends first on each socket
const ICE_SERVERS = 'ice_servers';

// The WebRTC setup messages on the controller socket. The channel is ready when the service gave the ICE servers of
// the socket. Another channel of setup messages gives the same surface: `isReady`, `iceServers`, `send(message)`, and
// the handlers `onready` and `onmessage`
export class SocketSignaling {
  constructor() {
    this.socket = null;
    this.iceServers = null;
    this.onready = null;
    this.onmessage = null;
  }

  // Carry the setup messages on `socket`, in place of the socket before it
  attach(socket) {
    this.socket = socket;
    this.iceServers = null;
    socket.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (!(SIGNAL in data)) return;
      const message = data[SIGNAL];
      if (message.type !== ICE_SERVERS) {
        this.onmessage?.(message);
        return;
      }
      this.iceServers = message.iceServers;
      this.onready?.();
    };
  }

  get isReady() {
    return this.iceServers !== null && this.socket.readyState === WebSocket.OPEN;
  }

  send(message) {
    if (this.isReady) this.socket.send(JSON.stringify({ [SIGNAL]: message }));
  }
}

// The label of the data channel of the controller messages (`CONTROLLER_CHANNEL` of `positronic/drivers/webxr.py`)
const CONTROLLER_CHANNEL = 'controllers';

// The controller messages on a data channel of the video connection. The channel is unordered and does not send a lost
// message again: the next message replaces it. While the channel holds a message that did not go out, the page sends no
// message. `onmessage` gets each message of the service on the channel, and `onopen` runs for each new channel
export class ControllerChannel {
  constructor() {
    this.channel = null;
    this.onmessage = null;
    this.onopen = null;
  }

  // Send on a new channel of `connection`, in place of the channel before it
  open(connection) {
    const channel = connection.createDataChannel(CONTROLLER_CHANNEL, { ordered: false, maxRetransmits: 0 });
    channel.onmessage = (event) => this.onmessage?.(JSON.parse(event.data));
    this.channel = channel;
    this.onopen?.();
  }

  get isOpen() {
    return this.channel?.readyState === 'open';
  }

  send(message) {
    if (!this.isOpen || this.channel.bufferedAmount > 0) return;
    this.channel.send(JSON.stringify(message));
  }
}

// The losses of tracking of each hand since the page loaded (`LOSSES_FIELD` of `positronic/drivers/webxr.py`). The count
// comes before the path and the drop of a message, so a later message gives a loss that its own message did not
class TrackingLosses {
  #counts = { left: 0, right: 0 };
  #tracked = { left: false, right: false };

  // Count each hand that `controllers` does not track and the message before tracked, and return the counts by hand
  count(controllers) {
    for (const hand of Object.keys(this.#counts)) {
      const tracked = Boolean(controllers[hand]);
      if (this.#tracked[hand] && !tracked) this.#counts[hand] += 1;
      this.#tracked[hand] = tracked;
    }
    return { ...this.#counts };
  }
}

// The field of a controller message with the frame counts of the page, and its fields (`FRAMES_FIELD`, `LATE_FRAMES`
// and `POSELESS_FRAMES` of `positronic/drivers/webxr.py`)
const FRAMES_FIELD = 'frames';
const LATE_FRAMES = 'late';
const POSELESS_FRAMES = 'poseless';

// The late frames and the frames with no head pose since the page loaded. The headset can show the room in
// place of a frame that the page did not draw
export class FrameCounts {
  // A frame is late when it comes more than this many frame times after the frame before it
  static #LATE_FRAME_TIMES = 1.5;
  #late = 0;
  #poseless = 0;
  #frameRate = null;
  #lastMs = null;

  // The next frame is then not late, as the first frame of a session
  forgetLastFrame() {
    this.#lastMs = null;
  }

  // Count the frame at `timeMs`, for a session of `frameRate` frames a second, or undefined where the browser gives
  // none
  count(timeMs, frameRate, hasPose) {
    this.#frameRate = frameRate ?? null;
    if (this.#frameRate !== null && this.#lastMs !== null) {
      const frameTimes = (timeMs - this.#lastMs) * this.#frameRate / 1000;
      if (frameTimes > FrameCounts.#LATE_FRAME_TIMES) this.#late += 1;
    }
    if (!hasPose) this.#poseless += 1;
    this.#lastMs = timeMs;
  }

  get counts() {
    return { [LATE_FRAMES]: this.#frameRate === null ? null : this.#late, [POSELESS_FRAMES]: this.#poseless };
  }
}

// The field of a message on `/ws` that says whether the page is a viewer, whose controllers do nothing (`VIEWER_FIELD`
// of `positronic/drivers/webxr.py`)
const VIEWER = 'viewer';

// `onMessage(session, message)` gets each message of the service while the immersive session runs. The page sends its
// controller messages on `controllerChannel` (a `ControllerChannel`) while it is open, else on `/ws`, so the control
// works with no video
export function startXRApp({ onInit, onFrame, onEveryFrame, readRendered, onMessage, controllerChannel = null, referenceSpace = 'local', domOverlayRoot = (typeof document !== 'undefined' ? document.body : null) }) {
  let websocket = null;
  let xrSession = null;
  const signaling = new SocketSignaling();
  const losses = new TrackingLosses();
  const frames = new FrameCounts();
  let xrButton = null;
  let xrRefSpace = null;
  let scene = null, camera = null, renderer = null, gl = null;

  function initGL() {
    if (gl) return;
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
    const webglCanvas = document.createElement('canvas');
    renderer = new THREE.WebGLRenderer({ canvas: webglCanvas, antialias: true, alpha: true, xrCompatible: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.xr.enabled = true;
    document.body.appendChild(renderer.domElement);
    gl = renderer.getContext();
    const ambientLight = new THREE.AmbientLight(0xffffff, 1.0);
    scene.add(ambientLight);
    if (typeof onInit === 'function') {
      onInit({ scene, camera, renderer, signaling });
    }
  }

  function onRequestSession() {
    const sessionInit = {
      optionalFeatures: ['local-floor', 'dom-overlay']
    };
    if (domOverlayRoot) {
      sessionInit.domOverlay = { root: domOverlayRoot };
    }
    return navigator.xr.requestSession(SESSION_MODE, sessionInit).then((session) => {
      xrButton.setSession(session);
      onSessionStarted(session);
    });
  }

  function onSessionStarted(session) {
    xrSession = session;
    frames.forgetLastFrame();
    session.addEventListener('end', onSessionEnded);
    session.addEventListener('visibilitychange', () => rendered.delete(session));
    initGL();
    renderer.xr.setSession(session);
    try { document.body && document.body.classList.add('xr-active'); } catch {}
    session.requestReferenceSpace(referenceSpace).then((refSpace) => {
      xrRefSpace = refSpace;
      session.requestAnimationFrame(onXRFrame);
    });
  }

  function onSessionEnded(event) {
    // Always reset button state on session end
    xrSession = null;
    xrButton.setSession(null);
    try { document.body && document.body.classList.remove('xr-active'); } catch {}
  }

  function takeMessage(message) {
    if (xrSession && typeof onMessage === 'function') onMessage(xrSession, message);
  }
  if (controllerChannel !== null) controllerChannel.onmessage = takeMessage;

  function sendControllers(controllers) {
    // The timestamp is on the monotonic clock of the page, so that the service can find a message that comes late
    const payload = {
      controllers, losses: losses.count(controllers), [FRAMES_FIELD]: frames.counts, timestamp: performance.now()
    };
    if (controllerChannel?.isOpen) {
      controllerChannel.send(payload);
    } else if (websocket.readyState === WebSocket.OPEN) {
      websocket.send(JSON.stringify(payload));
    }
  }

  // An input sampled before the draw belongs to the last frame rendered in this XR session.
  const rendered = new WeakMap();
  function onXRFrame(t, frame) {
    const session = frame.session;
    const pose = frame.getViewerPose(xrRefSpace);
    frames.count(t, session.frameRate, Boolean(pose));
    const view = pose?.views[0] ?? null;
    // Count presses through a gap, but only a new visible render can authorize another press.
    if (!view || session.visibilityState !== 'visible') rendered.delete(session);
    const everyFrame = onEveryFrame?.({ frame, session, refSpace: xrRefSpace, rendered: rendered.get(session) });
    if (view) {
      const glLayer = session.renderState.baseLayer;
      const viewport = glLayer.getViewport(view);
      gl.bindFramebuffer(gl.FRAMEBUFFER, glLayer.framebuffer);
      gl.viewport(viewport.x, viewport.y, viewport.width, viewport.height);
      camera.matrix.fromArray(view.transform.matrix);
      camera.projectionMatrix.fromArray(view.projectionMatrix);
      camera.updateMatrixWorld(true);
    }

    // A missing viewer pose can coincide with the only frame that loses a hand.
    const controllers = onFrame?.({ frame, session, refSpace: xrRefSpace, view, scene, camera, renderer, everyFrame });
    if (view) {
      renderer.render(scene, camera);
      if (readRendered && session.visibilityState === 'visible') {
        rendered.set(session, readRendered(renderer.xr, session, camera));
      }
      if (controllers) sendControllers(controllers);
    } else if (controllers) {
      losses.count(controllers);
    }
    session.requestAnimationFrame(onXRFrame);
  }

  // A page that is not paired connects again only with a new key: the key of a new fragment, or a key that another
  // page stored. A retry with the same key fails again, and the server logs each refusal. A paired page keeps its key.
  let notPaired = false;
  // Whether the page is a viewer, from the last message of the server about it on this socket
  let isViewer = false;

  function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    websocket = new WebSocket(`${protocol}//${window.location.host}${withPairingKey('/ws')}`);
    signaling.attach(websocket);
    isViewer = false;
    websocket.addEventListener('open', () => showNotPaired(false));
    websocket.addEventListener('message', (event) => {
      const message = JSON.parse(event.data);
      isViewer = message[VIEWER] ?? isViewer;
      takeMessage(message);
    });
    websocket.onclose = (event) => {
      if (event.code === PHONE_BUSY_CODE) {
        const notice = document.querySelector('header');
        if (notice) notice.textContent = 'Another phone is connected. Close that page, then reload this one.';
        return;
      }
      if (event.code !== NOT_PAIRED_CODE) {
        console.log('Controller WebSocket closed, attempting to reconnect...');
        setTimeout(connectWebSocket, 1000);
        return;
      }
      notPaired = true;
      showNotPaired(true);
      // Until the refusal, `connectWithNewKey` ignores a new key. So use a key that came while the WebSocket connected.
      connectWithNewKey(newestKey());
    };
  }

  function connectWithNewKey(key) {
    if (!notPaired || !key || key === pairingKey) return;
    pairingKey = key;
    notPaired = false;
    connectWebSocket();
  }

  window.addEventListener('hashchange', () => connectWithNewKey(takeFragmentKey()));
  window.addEventListener('storage', (event) => {
    if (event.key === PAIRING_STORAGE_KEY) connectWithNewKey(event.newValue);
  });
  connectWebSocket();

  // Attach button and enable
  xrButton = new WebXRButton({ onRequestSession, onEndSession: (s) => s.end() });
  document.querySelector('header')?.appendChild(xrButton.domElement);
  if (navigator.xr) {
    navigator.xr.isSessionSupported(SESSION_MODE).then((supported) => {
      xrButton.enabled = supported;
    });
  }

  // return handles for optional external use
  return {
    signaling,
    sendControllers,
    get scene() { return scene; },
    get camera() { return camera; },
    get renderer() { return renderer; },
    get isViewer() { return isViewer; },
    // The server answers the socket while it is open, and after it refused the key of the socket
    get serverAnswers() { return notPaired || websocket.readyState === WebSocket.OPEN; },
  };
}
