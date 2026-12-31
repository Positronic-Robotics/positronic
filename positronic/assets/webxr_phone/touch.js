// A virtual right controller for one relative arm. It sends the same samples as the XR phone.
import { controllerSample, withPairingKey } from '/core.js';
import { WebRTCVideo } from '/webrtc-video.js';

const HEADSET_CAMERA = 'headset_camera';
const INPUT_ROUTE = '/input';
const VIEW_TIMEOUT_MS = 750;
const XY_METRES_PER_SECOND = 0.06;
const Z_METRES_PER_SECOND = 0.038;
const HAND_AXES = [Math.SQRT1_2, Math.SQRT1_2, 0, 0];

export function hold(button, start, move, stop) {
  let owner = null;
  button.onpointerdown = event => {
    if (owner !== null || button.disabled || button.inert) return;
    button.setPointerCapture(event.pointerId);
    owner = event.pointerId;
    start(event);
  };
  button.onpointermove = event => {
    if (owner === event.pointerId) move?.(event);
  };
  const release = (lifted = false) => {
    owner = null;
    stop?.(lifted);
  };
  button.onpointerup = button.onpointercancel = button.onlostpointercapture = event => {
    if (event.pointerId === owner) release(event.type === 'pointerup');
  };
  return release;
}

// Rotate gravity into the current screen axes. A new press sets the neutral direction.
function gravity(event) {
  if (![event.beta, event.gamma].every(Number.isFinite)) return null;
  const rad = Math.PI / 180;
  const beta = event.beta * rad, gamma = event.gamma * rad;
  const angle = (screen.orientation?.angle ?? window.orientation ?? 0) * rad;
  const x = Math.sin(gamma) * Math.cos(beta), y = -Math.sin(beta);
  return [x * Math.cos(angle) - y * Math.sin(angle), x * Math.sin(angle) + y * Math.cos(angle),
          Math.cos(gamma) * Math.cos(beta)];
}

export function startTouch({ signaling, sendControllers }, controls) {
  const { controllerChannel, buttons, presses, pressViews, setGrip, trigger, cancel, releaseAll, releaseSlider, fields, phases } = controls;
  const get = id => document.getElementById(id);
  const root = get('touch'), video = root.querySelector('video'), notice = root.querySelector('.notice');
  if (!window.RTCPeerConnection || !video.requestVideoFrameCallback) {
    get('useTouch').textContent = 'Touch needs a browser with live video';
    return null;
  }
  const pad = get('pad'), knob = pad.querySelector('i'), tilt = get('tilt');
  root.hidden = false;
  document.body.classList.add('touch');
  const stream = new WebRTCVideo(signaling, video, controllerChannel);
  // The displayed image must be newer than a recent poll on the same camera.
  // The page and service clocks need not agree.
  let polls = [];
  let answerImages = {};
  function liveImage(now) {
    polls = polls.filter(poll => now - poll.requestAt < VIEW_TIMEOUT_MS);
    if (state[fields.phase] !== phases.running) return null;
    const image = stream.timing?.shownImage;
    return polls.some(poll => image > poll.count) ? image : null;
  }

  // A press count can first arrive in a later sample, after the picture changed.
  function press(name) {
    const image = sending === 'controls' ? liveImage(performance.now()) : null;
    if (name === 'control') {
      // The service may already have stopped since its last status report. Never toggle it back on.
      if (driving || state[fields.control]) {
        stopMotion();
        return false;
      }
      if (image === null || !Number.isFinite(state[fields.grip])) return false;
    }
    if (name === 'trial' && state[fields.phase] === phases.running && image === null) return false;
    if (name === 'trial') answerImages.confirm_image = image;
    if (name === 'cancel') answerImages.cancel_image = image;
    return true;
  }

  const position = [0, 0, 0], speed = [0, 0, 0];
  function steer(x, y) {
    const length = Math.max(1, Math.hypot(x, y));
    speed[0] = x / length;
    speed[2] = y / length;
    knob.style.transform = `translate(${speed[0] * pad.clientWidth * 0.34}px, ${speed[2] * pad.clientHeight * 0.32}px)`;
  }
  function allowMotion() {
    if (driving && state[fields.control] && liveImage(performance.now()) !== null) return true;
    stopMotion();
    return false;
  }
  function drag(event) {
    if (!allowMotion()) return;
    const rect = pad.getBoundingClientRect();
    steer(2 * (event.clientX - rect.left) / rect.width - 1, 2 * (event.clientY - rect.top) / rect.height - 1);
  }
  const releasePad = hold(pad, drag, drag, () => steer(0, 0));
  const heights = ['up', 'down'].map((id, index) => hold(get(id), () => {
    if (allowMotion()) speed[1] = index === 0 ? 1 : -1;
  }, null, () => { speed[1] = 0; }));
  let angle = null, neutral = null, tiltedAt = -Infinity;
  const releaseTilt = hold(tilt, () => {
    if (!allowMotion()) return;
    releasePad();
    if (!angle || performance.now() - tiltedAt > 500) {
      tilt.textContent = 'Move phone, then hold again';
      return;
    }
    neutral = angle;
    tilt.setAttribute('aria-pressed', 'true');
  }, null, () => {
    neutral = null;
    tilt.setAttribute('aria-pressed', 'false');
    steer(0, 0);
  });
  window.addEventListener('deviceorientation', event => {
    angle = gravity(event);
    if (!angle) {
      if (neutral) releaseTilt();
      return;
    }
    tiltedAt = performance.now();
    if (tilt.textContent === 'Move phone, then hold again') tilt.textContent = 'Hold to tilt phone';
    if (!neutral || !allowMotion()) return;
    const curve = x => Math.sign(x) * Math.max(0, Math.abs(x) - 0.025) / 0.24;
    steer(curve(angle[0] - neutral[0]), curve(angle[2] * neutral[1] - angle[1] * neutral[2]));
  });
  const pressTilt = tilt.onpointerdown;
  const orientation = window.DeviceOrientationEvent;
  if (!orientation) tilt.hidden = true;
  else if (orientation.requestPermission) {
    tilt.textContent = 'Enable phone tilt';
    tilt.onpointerdown = null;
    tilt.onclick = async () => {
      try {
        if (await orientation.requestPermission() !== 'granted') {
          tilt.textContent = 'Tilt blocked';
          return;
        }
      } catch (error) {
        // The pad works without motion permission. Leave tilt disconnected until permission succeeds.
        if (error.name !== 'NotAllowedError') throw error;
        console.error('Motion permission refused for tilt steering', error);
        tilt.textContent = 'Tilt blocked';
        return;
      }
      tilt.textContent = 'Hold to tilt phone';
      tilt.onclick = null;
      tilt.onpointerdown = pressTilt;
    };
  }
  const grips = ['openGrip', 'closeGrip'].map((id, value) => hold(get(id), () => {
    if (allowMotion()) setGrip(value);
  }));

  const motionButtons = root.querySelectorAll('.movement button');
  let driving = false;
  function enableMotion(on) {
    if (!on) {
      releasePad();
      releaseTilt();
      heights.forEach(release => release());
      grips.forEach(release => release());
      releaseSlider();
    }
    driving = on;
    get('gripSlider').inert = !on;
    for (const button of motionButtons) button.disabled = !on;
    pad.inert = !on;
  }

  let state = {}, stateAt = -Infinity, last = performance.now();
  let socket = signaling.socket, blurred = false, sending = null, waitingForOff = true;
  let stoppedAt = -Infinity;
  let sentGrip = buttons[trigger], pendingStop = null;
  const activeChannel = () => controllerChannel.isOpen ? controllerChannel.channel : null;
  let channel = activeChannel();
  // A busy data channel drops the next sample, which can contain the release.
  const connected = () => signaling.isReady && signaling.socket.bufferedAmount < 2048 &&
    !activeChannel()?.bufferedAmount;
  const releaseButton = get('releaseControl');
  let releaseView = null, releasing = false;
  function canRelease() {
    return state[fields.confirmTap] === controls.handBack && controls.buttonView() === state[fields.buttonView] &&
      (state[fields.control] || state[fields.paused]) && liveImage(performance.now()) !== null;
  }
  const cancelRelease = hold(releaseButton, () => {
    releaseView = canRelease() ? controls.buttonView() : null;
  }, null, lifted => {
    if (lifted && releaseView !== null && releaseView === controls.buttonView() && canRelease()) {
      presses[controls.release]++;
      pressViews[controls.release] = releaseView;
      releasing = true;
      releaseButton.disabled = true;
      enableMotion(false);
    }
    releaseView = null;
  });
  function sendTouch(image) {
    const right = controllerSample(position, HAND_AXES, buttons, presses, pressViews, controls.durations());
    right.touch = { trial: state[fields.trial], image, ...answerImages };
    sendControllers({ left: null, right });
  }
  function sendStop() {
    if (pendingStop && connected()) {
      if (pendingStop === 'pause') sendTouch(null);
      else sendControllers({ right: null, left: null });
      stoppedAt = performance.now();
      pendingStop = null;
    }
  }
  // A tracked sample without video pauses a correction. Loss of tracking ends the trial.
  const stopMotion = () => reset('pause');
  const interrupt = () => reset('disconnect');
  function reset(stop) {
    angle = null;
    enableMotion(false);
    releaseAll();
    cancelRelease();
    releaseButton.disabled = true;
    // A sent sample can be lost. Its count must not press Control after the release.
    presses.fill(0);
    releasing = false;
    answerImages = {};
    setGrip(sentGrip);
    get('btnA').disabled = get('btnB').disabled = get('btnCancel').disabled = true;
    polls = [];
    if (stop === 'disconnect') stateAt = -Infinity;
    waitingForOff = true;
    if (sending !== null || pendingStop === 'pause' || (stop === 'disconnect' && state[fields.trial])) {
      pendingStop = stop;
    }
    sending = null;
    sendStop();
  }
  interrupt();
  window.addEventListener('pagehide', interrupt);
  window.addEventListener('blur', () => { blurred = true; interrupt(); });
  window.addEventListener('focus', () => { blurred = false; });
  window.addEventListener('orientationchange', interrupt);
  document.addEventListener('visibilitychange', interrupt);

  const cameras = root.querySelector('nav');
  let requested = null, requestedAt = -Infinity;
  function updateCameras(names, shown) {
    if (names.join('\n') !== cameras.dataset.list) {
      cameras.dataset.list = names.join('\n');
      cameras.replaceChildren(...names.map(name => {
        const button = document.createElement('button');
        button.textContent = name.replace(/^image\./, '').replaceAll('_', ' ');
        button.onclick = async () => {
          if (name === state[fields.shown]) return;
          // Camera selection uses HTTP. A busy controller channel can delay only the release.
          stopMotion();
          if (!signaling.isReady) return;
          requested = name;
          requestedAt = performance.now();
          try {
            const response = await fetch(withPairingKey(INPUT_ROUTE), {
              method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: AbortSignal.timeout(1500),
              body: JSON.stringify({ [HEADSET_CAMERA]: name }),
            });
            if (!response.ok) throw new Error(response.statusText);
          } catch (error) {
            console.error('Cannot change camera:', error);
            if (requested === name) requested = null;
          }
        };
        return button;
      }));
    }
    if (shown === requested || !names.includes(requested) || performance.now() - requestedAt >= 1500) requested = null;
    [...cameras.children].forEach((button, i) => button.setAttribute('aria-pressed', String(names[i] === shown)));
  }

  function update(next, requestAt) {
    const phaseChanged = next[fields.phase] !== state[fields.phase] || next[fields.trial] !== state[fields.trial];
    if (phaseChanged || next[fields.shown] !== state[fields.shown]) {
      if (phaseChanged) sentGrip = 0;
      stopMotion();
    }
    polls.push({ count: next[fields.imageCount], requestAt });
    if (next[fields.control] === false && Number.isFinite(next[fields.grip])) {
      sentGrip = next[fields.grip];
      setGrip(sentGrip);
    }
    if (next[fields.buttonView] !== state[fields.buttonView]) {
      cancelRelease();
      releasing = false;
    }
    state = next;
    stateAt = requestAt;
    if (!pendingStop && requestAt > stoppedAt && state[fields.control] === false) waitingForOff = false;
    updateCameras(state[fields.cameras] || [], state[fields.shown]);
  }

  function tick() {
    const now = performance.now(), elapsed = now - last;
    last = now;
    sendStop();
    let pause = '';
    const running = state[fields.phase] === phases.running;
    const image = liveImage(now);
    const stalled = running && image === null;
    const noVideo = !state[fields.paused] ? 'No live video · check robot' : 'Paused · waiting for live video';
    // Keep a continuous Give up hold through brief recoveries, with the image from the original press.
    const givingUp = running && !driving && state[fields.control] === false && buttons[cancel] === 1;
    const stopOnly = stalled || (givingUp && sending === 'giveUp');
    const previousChannel = channel;
    channel = activeChannel();
    const lostChannel = previousChannel !== null && previousChannel !== channel;
    if (!connected() || socket !== signaling.socket || lostChannel || elapsed > 250) {
      socket = signaling.socket;
      interrupt();
      pause = 'Paused · waiting for connection';
    } else if (document.hidden || blurred) pause = 'Paused · return to this page';
    else if (now - stateAt >= VIEW_TIMEOUT_MS) pause = 'Paused · waiting for the service';
    else if (state[fields.phase] === phases.ended) pause = 'Trial ended';
    else if (!running && state[fields.phase] !== phases.readyWait) pause = 'Waiting for a trial';
    else if (!state[fields.trial]) pause = 'Touch unavailable for this session';
    else if (!state[fields.shown]) pause = 'Touch needs a camera';
    else if (requested !== null) pause = 'Changing camera';
    // Each button sample carries a pose. Release the clutch before accepting a new Give up hold.
    else if (stalled && ((sending === 'controls' && !givingUp) || waitingForOff || state[fields.control] !== false)) {
      pause = noVideo;
    } else if (waitingForOff || (state[fields.control] && (!state[fields.tracked] || sending === 'giveUp'))) {
      pause = 'Waiting for control to stop';
    }
    if (pause) {
      if (sending !== null) stopMotion();
      else if (running && state[fields.trial] && connected() && !document.hidden && !blurred && now - stateAt < VIEW_TIMEOUT_MS) {
        sendTouch(null);
      }
      if (notice.textContent !== pause) notice.textContent = pause;
      return;
    }

    const returning = state[fields.handingBack] === true || releasing;
    const moving = running && !returning && !stalled && state[fields.control] === true && state[fields.tracked] === true;
    if (moving !== driving) enableMotion(moving);
    pad.inert = !moving || tilt.getAttribute('aria-pressed') === 'true';
    let hint = 'Tap Ready to start';
    if (running) {
      if (returning) hint = 'Releasing control';
      else if (state[fields.paused]) hint = 'Paused · you have control';
      else hint = moving ? 'You have control · drag to move' : 'Not controlling';
    }
    const haveGrip = Number.isFinite(state[fields.grip]);
    if (running && !haveGrip) hint = 'Waiting for the gripper';
    if (stalled) hint = noVideo;
    if (tilt.getAttribute('aria-pressed') === 'true' && now - tiltedAt > 500) {
      releaseTilt();
      hint = 'No tilt signal · drag to move';
    }
    if (notice.textContent !== hint) notice.textContent = hint;
    if (moving) {
      const seconds = Math.min(elapsed, 50) / 1000;
      position[0] += speed[0] * seconds * XY_METRES_PER_SECOND;
      position[1] += speed[1] * seconds * Z_METRES_PER_SECOND;
      position[2] += speed[2] * seconds * XY_METRES_PER_SECOND;
    }
    sendTouch(image);
    sentGrip = buttons[trigger];
    sending = stopOnly ? 'giveUp' : 'controls';
    get('btnA').disabled = !running || returning || stopOnly || (!moving && !haveGrip);
    releaseButton.disabled = !running || returning || stopOnly || !canRelease();
    get('btnB').disabled = stopOnly;
    get('btnCancel').disabled = false;
  }
  setInterval(tick, 33);
  return { update, interrupt, press, allowMotion };
}
