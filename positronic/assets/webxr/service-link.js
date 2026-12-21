// The connection of the page to the service: the answers of `/state` and the controller socket. The connection is lost
// when, for `limitMs`, no state answer came or the server did not answer the controller socket. Times are in ms of
// `performance.now()`
export class ServiceLink {
  #limitMs;
  #answerAt;
  #socketAt;

  // `now` is the time that the page starts to connect
  constructor(limitMs, now) {
    this.#limitMs = limitMs;
    this.#answerAt = now;
    this.#socketAt = now;
  }

  takeAnswer(now) {
    this.#answerAt = now;
  }

  // Take whether the server answers the controller socket at `now`
  takeSocket(now, answers) {
    if (answers) this.#socketAt = now;
  }

  isLostAt(now) {
    return now - Math.min(this.#answerAt, this.#socketAt) >= this.#limitMs;
  }
}
