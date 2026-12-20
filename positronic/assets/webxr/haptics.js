// A short buzz of a controller, at the start of a contact of the arm that it drives
const BUZZ_INTENSITY = 0.8;
const BUZZ_MS = 80;
// A light pulse of a controller whose arm is near a limit
const LIMIT_PULSE_INTENSITY = 0.4;
const LIMIT_PULSE_MS = 50;
// The field of a message on `/ws` to the page that names the hands whose controllers buzz (`positronic.drivers.webxr`)
const BUZZ = 'buzz';
// The field of a reply on the controller channel with the count of the buzzes of each hand
const BUZZ_COUNTS = 'buzz_counts';

// Pulse each controller of `session` whose hand is in `hands` at `intensity` from 0 to 1 for `ms`. A controller with no
// haptic actuator does nothing
export function pulse(session, hands, intensity, ms) {
  for (const inputSource of session.inputSources) {
    if (!hands.includes(inputSource.handedness) || !inputSource.gamepad) continue;
    const gamepad = inputSource.gamepad;
    const actuator = gamepad.hapticActuators?.[0];
    if (actuator?.pulse) {
      actuator.pulse(intensity, ms);
    } else if (gamepad.vibrationActuator?.playEffect) {
      gamepad.vibrationActuator.playEffect('dual-rumble', {
        duration: ms, strongMagnitude: intensity, weakMagnitude: intensity,
      });
    }
  }
}

// Buzz each controller of `session` whose hand the `buzz` field of `message` names. A message with no `buzz` field does
// nothing
export function buzz(session, message) {
  pulse(session, message[BUZZ] ?? [], BUZZ_INTENSITY, BUZZ_MS);
}

// Pulse each controller of `session` whose hand is in `hands`, lighter and shorter than a buzz
export function pulseHands(session, hands) {
  pulse(session, hands, LIMIT_PULSE_INTENSITY, LIMIT_PULSE_MS);
}

// The buzzes of the messages of the service. A reply on the controller channel can be lost or come late, so it has the
// buzz count of each hand, and a hand buzzes when its count is above each count before it. The first counts of the page
// buzz nothing
export class BuzzCounts {
  constructor() {
    this.counts = null;
  }

  // Start again from the next counts: the service of a new channel can have started again and count from zero
  reset() {
    this.counts = null;
  }

  take(session, message) {
    const counts = message[BUZZ_COUNTS];
    if (counts === undefined) {
      buzz(session, message);
      return;
    }
    const highest = this.counts;
    this.counts = { ...highest };
    for (const [hand, count] of Object.entries(counts)) this.counts[hand] = Math.max(count, highest?.[hand] ?? count);
    if (highest === null) return;
    const grown = Object.keys(counts).filter((hand) => counts[hand] > (highest[hand] ?? counts[hand]));
    if (grown.length > 0) buzz(session, { [BUZZ]: grown });
  }
}
