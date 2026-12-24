// The keys of the window that give the controls, by `KeyboardEvent.key`.
export const KEY_CONTROL = { Enter: 'confirm', Escape: 'cancel' };

// The controls that are down, and the press count of each since the load or the last loss of focus.
export class WindowKeys {
  down = new Set();
  pressViews = {};
  presses = Object.fromEntries(Object.values(KEY_CONTROL).map((control) => [control, 0]));

  // A zero sample must reach the service before a new press can reuse the previous count.
  #reset = this.#current();

  // Take a key down, and return whether the key gives a control. A key that repeats is no new press.
  press(key, repeat, view) {
    const control = KEY_CONTROL[key];
    if (control === undefined) return false;
    if (!repeat) {
      this.pressViews[control] = view;
      this.down.add(control);
      this.presses[control] += 1;
    }
    return true;
  }

  // Take a key up, and return whether its control goes up.
  release(key) {
    return this.down.delete(KEY_CONTROL[key]);
  }

  // Focus loss cancels the gesture. Reset the counts so a synthetic key up cannot hand back.
  releaseAll() {
    this.down.clear();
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
    return { down: [...this.down], presses: { ...this.presses }, press_views: { ...this.pressViews } };
  }
}
