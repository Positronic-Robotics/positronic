// The keys of the window that give the controls, by `KeyboardEvent.key`.
export const KEY_CONTROL = { Enter: 'confirm', Escape: 'cancel' };

// The controls that are down, and the press count of each since the load or the last loss of focus.
export class WindowKeys {
  down = new Set();
  pressViews = {};
  #started = {};
  #heldMs = {};
  presses = Object.fromEntries(Object.values(KEY_CONTROL).map((control) => [control, 0]));

  // A zero sample must reach the service before a new press can reuse the previous count.
  #reset = this.#current();

  // Take a key down, and return whether the key gives a control. A key that repeats is no new press.
  press(key, repeat, view, at = performance.now()) {
    const control = KEY_CONTROL[key];
    if (control === undefined) return false;
    if (!repeat) {
      this.#started[control] = at;
      delete this.#heldMs[control];
      this.pressViews[control] = view;
      this.down.add(control);
      this.presses[control] += 1;
    }
    return true;
  }

  // Take a key up, and return whether its control goes up.
  release(key) {
    const control = KEY_CONTROL[key];
    if (!this.down.delete(control)) return false;
    this.#heldMs[control] = Math.ceil(performance.now() - this.#started[control]);
    delete this.#started[control];
    return true;
  }

  // Focus loss cancels the gesture. Reset the counts so a synthetic key up cannot hand back.
  releaseAll() {
    this.down.clear();
    this.#started = {};
    this.#heldMs = {};
    this.pressViews = {};
    for (const control of Object.keys(this.presses)) this.presses[control] = 0;
    this.#reset = this.#current();
  }

  // The body of a `/keys` request. Keep a focus loss even when the page combines several changes.
  sample() {
    return this.#reset ?? this.#current();
  }

  delivered(sample) {
    if (this.#reset === sample) this.#reset = null;
  }

  #current() {
    const held = { ...this.#heldMs };
    for (const control of this.down) held[control] = Math.floor(performance.now() - this.#started[control]);
    return {
      down: [...this.down], presses: { ...this.presses }, press_views: { ...this.pressViews },
      held_ms: held,
    };
  }
}
