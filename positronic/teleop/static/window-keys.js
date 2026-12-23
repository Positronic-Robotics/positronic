// The keys of the window that give the controls, by `KeyboardEvent.key`.
export const KEY_CONTROL = { Enter: 'confirm', Escape: 'cancel' };

// The controls that keys of the window give: the ones that are down, and the press count of each since the load.
export class WindowKeys {
  down = new Set();
  presses = Object.fromEntries(Object.values(KEY_CONTROL).map((control) => [control, 0]));

  // Take a key down, and return whether the key gives a control. A key that repeats is no new press.
  press(key, repeat) {
    const control = KEY_CONTROL[key];
    if (control === undefined) return false;
    if (!repeat) {
      this.down.add(control);
      this.presses[control] += 1;
    }
    return true;
  }

  // Take a key up, and return whether its control goes up.
  release(key) {
    return this.down.delete(KEY_CONTROL[key]);
  }

  // A window that loses the focus gets no key up, so each control goes up.
  releaseAll() {
    this.down.clear();
  }

  // The body of a `/keys` request.
  sample() {
    return { down: [...this.down], presses: { ...this.presses } };
  }
}
