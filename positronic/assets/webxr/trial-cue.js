import { pulse } from './haptics.js';

// The cue: two rising tones, and a pulse of both controllers
const TONES_HZ = [660, 990];
const TONE_SEC = 0.15;
const VOLUME = 0.3;
const PULSE_HANDS = ['left', 'right'];
const PULSE_INTENSITY = 1.0;
const PULSE_MS = 300;

// The cue of each trial that starts to wait for Ready. The browser plays no sound before a user gesture, so the page
// calls `unlockAudio` in a gesture, such as the press that enters XR
export class TrialCue {
  #audio = null;
  #waiting = false;

  unlockAudio() {
    this.#audio ??= new AudioContext();
    this.#audio.resume();
  }

  // Take whether the trial waits for Ready, and cue a wait that was not there at the last call. `session` is the XR
  // session, or null outside XR
  take(session, waiting) {
    if (waiting && !this.#waiting) {
      this.#playTones();
      if (session) pulse(session, PULSE_HANDS, PULSE_INTENSITY, PULSE_MS);
    }
    this.#waiting = waiting;
  }

  // A context that is not running would play the tones late, when it runs again
  #playTones() {
    const audio = this.#audio;
    if (audio === null) return;
    if (audio.state !== 'running') {
      audio.resume();
      return;
    }
    TONES_HZ.forEach((hz, index) => {
      const start = audio.currentTime + index * TONE_SEC;
      const oscillator = new OscillatorNode(audio, { frequency: hz });
      const gain = new GainNode(audio, { gain: 0 });
      gain.gain.setValueAtTime(0, start);
      gain.gain.linearRampToValueAtTime(VOLUME, start + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.001, start + TONE_SEC);
      oscillator.connect(gain).connect(audio.destination);
      oscillator.start(start);
      oscillator.stop(start + TONE_SEC);
    });
  }
}
