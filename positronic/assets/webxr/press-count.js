// The presses of each button of one controller since the page loaded.
export class PressCounter {
  #counts = [];
  #down = [];
  #views = [];
  #started = [];
  #lastUp = [];
  #heldMs = [];

  // Count each button that is down in `pressed` and was not down in the previous call, and return all the counts
  count(pressed, view = null) {
    const now = performance.now();
    this.#heldMs = pressed.map((down, i) => {
      if (down) return this.#down[i] ? Math.floor(now - this.#started[i]) : 0;
      // Between the last up frame and the first down frame the wearer could already be holding B.
      return this.#down[i] ? Math.ceil(now - (this.#lastUp[i] ?? 0)) : this.#heldMs[i] ?? 0;
    });
    this.#lastUp = pressed.map((down, i) => down ? this.#lastUp[i] : now);
    this.#started = pressed.map((down, i) => down && !this.#down[i] ? now : this.#started[i]);
    this.#views = pressed.map((down, index) => down && !this.#down[index] ? view : this.#views[index] ?? null);
    this.#counts = pressed.map((down, index) => (this.#counts[index] ?? 0) + (down && !this.#down[index] ? 1 : 0));
    this.#down = [...pressed];
    return [...this.#counts];
  }

  get heldMs() {
    return [...this.#heldMs];
  }

  get pressViews() {
    return [...this.#views];
  }

  get counts() {
    return [...this.#counts];
  }
}

// Count the presses of each controller of `session` with its counter in `counters`, by hand, and return the counts by
// hand. A page calls it in each XR frame, also in a frame with no pose, so that no press between two poses is lost
export function countPresses(session, counters, view = null) {
  for (const inputSource of session.inputSources) {
    const counter = counters[inputSource.handedness];
    const buttons = inputSource.gamepad?.buttons;
    if (counter && buttons) counter.count(buttons.map(b => b.pressed), view);
  }
  return Object.fromEntries(Object.entries(counters).map(([hand, counter]) => [hand, counter.counts]));
}

// Y on the left gamepad controls the camera even when WebXR cannot track the grip.
const CAMERA_BUTTON = 5;
export function cameraButtonDown(session) {
  for (const source of session.inputSources) {
    if (source.handedness === 'left' && source.gamepad?.buttons[CAMERA_BUTTON]?.value > 0.5) return true;
  }
  return false;
}

// Count a lost controller even when a hand pose is still available.
export function controllerInFrame(inputSource, frame, refSpace, requiredButtons) {
  const buttons = inputSource.gamepad?.buttons;
  if (!buttons || buttons.length < requiredButtons) return null;
  const gripPose = frame.getPose(inputSource.gripSpace, refSpace);
  if (!gripPose || gripPose.emulatedPosition) return null;
  const { position, orientation } = gripPose.transform;
  const values = buttons.map(b => b.value);
  return { position, orientation, values };
}

// The left stick of the gamepad, up and down: -1 at the top, 1 at the bottom, 0 with no left gamepad. The page reads it
// even when WebXR cannot track the grip
const STICK_Y_AXIS = 3;
export function leftStickY(session) {
  for (const source of session.inputSources) {
    if (source.handedness === 'left' && source.gamepad) return source.gamepad.axes[STICK_Y_AXIS] ?? 0;
  }
  return 0;
}
