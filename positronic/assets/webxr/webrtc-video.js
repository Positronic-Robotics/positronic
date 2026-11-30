// The headset video over WebRTC: one peer connection to the service, which receives one video track into a <video>
// element. The setup messages go over `signaling` (`SocketSignaling` of core.js). A data channel carries the timing of
// the frames, so the page measures the age of each frame and the stalls, and reports them to the service, which logs
// them (`positronic.drivers.webrtc`). The age of a frame runs from its age origin (`AGE_ORIGIN_TIMELINE`) to its show

// The types of the setup messages, and the label of the timing channel
const SIGNAL_TYPE = { offer: 'offer', answer: 'answer', candidate: 'candidate' };
const TIMING_CHANNEL = 'timing';
// With no new decoded frame for this long, the page connects again
const LOST_MS = 5000;

// Put H.264 first, which the headset decodes in hardware. A browser with no codec choice keeps its own order
function preferH264(transceiver) {
  if (typeof RTCRtpReceiver.getCapabilities !== 'function' || typeof transceiver.setCodecPreferences !== 'function') {
    return;
  }
  const codecs = RTCRtpReceiver.getCapabilities('video').codecs;
  const h264 = codecs.filter((codec) => codec.mimeType === 'video/H264');
  transceiver.setCodecPreferences([...h264, ...codecs.filter((codec) => codec.mimeType !== 'video/H264')]);
}

export class WebRTCVideo {
  constructor(signaling, video) {
    this.signaling = signaling;
    this.video = video;
    this.connection = null;
    this.timing = null;
    this.offerId = 0;
    this.framesDecoded = 0;
    this.lastDecodedAt = performance.now();
    // The newest shown frame: when it showed, and its age origin, or null while the page does not know it. Both on the
    // clock of `performance.now()`. It holds over a new connection, as the plane keeps the frame
    this.lastFrame = null;
    signaling.onopen = () => this.connect();
    signaling.onmessage = (message) => this.takeSignal(message);
    if (signaling.isOpen) this.connect();
    this.watchdog = setInterval(() => this.replaceLost(), 1000);
  }

  // A new peer connection, in place of the one before it
  connect() {
    this.closeConnection();
    const id = ++this.offerId;
    const connection = new RTCPeerConnection();
    this.connection = connection;
    const transceiver = connection.addTransceiver('video', { direction: 'recvonly' });
    preferH264(transceiver);
    this.timing = new FrameTiming(
      connection, connection.createDataChannel(TIMING_CHANNEL), this.video, (frame) => { this.lastFrame = frame; },
    );
    connection.ontrack = (event) => {
      this.video.srcObject = new MediaStream([event.track]);
      this.video.play().catch((error) => console.error('Cannot play the video:', error));
    };
    connection.onicecandidate = ({ candidate }) => {
      if (candidate) this.signaling.send({ type: SIGNAL_TYPE.candidate, id, ...candidate.toJSON() });
    };
    connection.onconnectionstatechange = () => console.log(`Video connection ${id}: ${connection.connectionState}`);
    this.framesDecoded = 0;
    this.lastDecodedAt = performance.now();
    connection.createOffer()
      .then((offer) => connection.setLocalDescription(offer))
      .then(() => {
        if (this.connection === connection) {
          this.signaling.send({ type: SIGNAL_TYPE.offer, id, sdp: connection.localDescription.sdp });
        }
      })
      .catch((error) => console.error('Cannot make the video offer:', error));
  }

  takeSignal(message) {
    if (message.type !== SIGNAL_TYPE.answer || message.id !== this.offerId || this.connection === null) return;
    this.connection.setRemoteDescription({ type: 'answer', sdp: message.sdp })
      .catch((error) => console.error('Cannot take the video answer:', error));
  }

  // Connect again when the connection failed or decodes no frame. The decoder count does not need the frame callbacks
  async replaceLost() {
    const connection = this.connection;
    if (connection === null || !this.signaling.isOpen) return;
    const stats = await connection.getStats();
    stats.forEach((entry) => {
      const decoded = entry.type === 'inbound-rtp' && entry.kind === 'video' ? entry.framesDecoded : undefined;
      if (typeof decoded === 'number' && decoded !== this.framesDecoded) {
        this.framesDecoded = decoded;
        this.lastDecodedAt = performance.now();
      }
    });
    const silentMs = performance.now() - this.lastDecodedAt;
    if (connection !== this.connection || (silentMs < LOST_MS && connection.connectionState !== 'failed')) return;
    console.log(`Video lost (no frame for ${Math.round(silentMs)} ms, ${connection.connectionState}), connecting again`);
    this.connect();
  }

  // The video lets go of the stream first: the ended track of a closed connection gives the video a black frame, which
  // the plane shows until the next connection sends a frame. With no stream, the plane keeps the last frame
  closeConnection() {
    this.video.srcObject = null;
    if (this.timing !== null) this.timing.close();
    if (this.connection !== null) this.connection.close();
    this.timing = null;
    this.connection = null;
  }

  // The age of the newest shown frame at `now`: `ageMs` from its age origin, or null while the page does not know it,
  // and `shownMs` from its show. Null before the first frame
  videoAge(now = performance.now()) {
    if (this.lastFrame === null) return null;
    const { shownAt, ageOriginAt } = this.lastFrame;
    return { ageMs: ageOriginAt === null ? null : now - ageOriginAt, shownMs: now - shownAt };
  }

  close() {
    clearInterval(this.watchdog);
    this.signaling.onopen = null;
    this.signaling.onmessage = null;
    this.closeConnection();
  }
}

// A gap between two shown frames above this is a stall
const STALL_MS = 250;
const PING_MS = 1000;
const REPORT_MS = 5000;
// The pings whose round trip the clock offset comes from: the one with the shortest round trip among them
const PING_SAMPLES = 10;
// The RTP clock of video, in ticks per ms
const RTP_TICKS_PER_MS = 90;
// The RTP timestamp is 32 bits, so it wraps each 13.3 hours
const RTP_CYCLE = 2 ** 32;
// The number of shown frames that must agree on the RTP offset before the page uses it
const OFFSET_VOTES = 3;
// The lead in votes of the RTP offset over each other offset. At a steady frame rate a shift by whole frames gets almost
// as many votes, and then the page keeps the age unknown rather than wrong
const OFFSET_LEAD = 2;
// The sent frames that the page keeps to find the RTP offset and the age of a shown frame: 3 s of frames at 30 frames
// per second
const SENT_KEPT = 90;

// The fields of a `FrameSent` and of a `VideoReport` of `positronic.drivers.webrtc`
const FRAME_SENT_FIELD = { frame: 'frame', ageMs: 'age_ms' };
const REPORT_FIELD = {
  seconds: 'seconds',
  frames: 'frames',
  agesMs: 'ages_ms',
  encoderAgesMs: 'encoder_ages_ms',
  stallsMs: 'stalls_ms',
  packetsLost: 'packets_lost',
  nacks: 'nacks',
  plis: 'plis',
  rttMs: 'rtt_ms',
  codec: 'codec',
};

// The page end of the timing channel. An encoder age goes from the hand-over of a frame to the encoder to its show on
// the page, and an age adds the age of the frame at the hand-over (`FrameSent`). The RTP timestamp of a frame is its
// sent time plus an offset that only the sender knows, so each pair of a shown frame and a `FrameSent` votes for it.
// The data channel and the video have no order between them, so a `FrameSent` can come before or after the show of its
// frame. `onShown` takes the newest shown frame: `shownAt`, and `ageOriginAt` or null, on the clock of
// `performance.now()`
class FrameTiming {
  constructor(connection, channel, video, onShown) {
    this.connection = connection;
    this.channel = channel;
    this.video = video;
    this.onShown = onShown;
    this.closed = false;
    this.clockSamples = [];
    this.clockOffsetMs = null;
    this.sent = [];
    // The shown frames with no age yet: `rtp`, and `at` on the clock of `performance.now()`
    this.unsettled = [];
    this.votes = new Map();
    this.rtpOffset = null;
    this.lastShownAt = null;
    this.startReport();
    channel.onmessage = (event) => this.take(JSON.parse(event.data));
    channel.onopen = () => {
      this.ping();
      this.pinger = setInterval(() => this.ping(), PING_MS);
      this.reporter = setInterval(() => this.report(), REPORT_MS);
    };
    const onFrame = (now, metadata) => {
      if (this.closed) return;
      this.shown(metadata);
      video.requestVideoFrameCallback(onFrame);
    };
    video.requestVideoFrameCallback(onFrame);
  }

  startReport() {
    this.since = performance.now();
    this.frames = 0;
    this.ages = [];
    this.encoderAges = [];
    this.stalls = [];
  }

  ping() {
    if (this.channel.readyState === 'open') this.channel.send(JSON.stringify({ ping: performance.now() }));
  }

  take(message) {
    if ('pong' in message) {
      const now = performance.now();
      this.clockSamples.push({ rttMs: now - message.pong, offsetMs: message.service_ms - (message.pong + now) / 2 });
      this.clockSamples = this.clockSamples.slice(-PING_SAMPLES);
      this.clockOffsetMs = this.clockSamples.reduce((best, sample) => (sample.rttMs < best.rttMs ? sample : best))
        .offsetMs;
      this.settle();
    } else if (FRAME_SENT_FIELD.frame in message) {
      const sent = { ticks: message[FRAME_SENT_FIELD.frame], ageMs: message[FRAME_SENT_FIELD.ageMs] };
      this.sent.push(sent);
      if (this.sent.length > SENT_KEPT) this.sent.shift();
      this.vote(this.unsettled.map(({ rtp }) => rtp), [sent]);
      this.settle();
    }
  }

  shown(metadata) {
    const at = metadata.presentationTime;
    if (this.lastShownAt !== null && at - this.lastShownAt > STALL_MS) this.stalls.push(at - this.lastShownAt);
    this.lastShownAt = at;
    this.frames++;
    this.onShown({ shownAt: at, ageOriginAt: null });
    const rtp = metadata.rtpTimestamp;
    if (rtp === undefined) return;
    this.vote([rtp], this.sent);
    this.unsettled.push({ rtp, at });
    if (this.unsettled.length > SENT_KEPT) this.unsettled.shift();
    this.settle();
  }

  // Give an age to each unsettled frame whose `FrameSent` came, and its age origin to the newest shown frame
  settle() {
    if (this.rtpOffset === null || this.clockOffsetMs === null) return;
    this.unsettled = this.unsettled.filter(({ rtp, at }) => {
      // The sent time of the frame is the one of its RTP timestamp nearest to the time of its show
      const wrapped = (rtp - this.rtpOffset) >>> 0;
      const shownTicks = (at + this.clockOffsetMs) * RTP_TICKS_PER_MS;
      const ticks = wrapped + RTP_CYCLE * Math.round((shownTicks - wrapped) / RTP_CYCLE);
      const sent = this.sent.find((frame) => frame.ticks === ticks);
      if (sent === undefined) return true;
      const encoderAgeMs = at + this.clockOffsetMs - ticks / RTP_TICKS_PER_MS;
      this.encoderAges.push(encoderAgeMs);
      this.ages.push(encoderAgeMs + sent.ageMs);
      if (at === this.lastShownAt) this.onShown({ shownAt: at, ageOriginAt: at - encoderAgeMs - sent.ageMs });
      return false;
    });
  }

  // Each pair of a shown frame and a sent frame votes once, when the later of the two comes. The true offset is the
  // same for each frame
  vote(rtps, sent) {
    if (this.rtpOffset !== null) return;
    for (const rtp of rtps) {
      for (const { ticks } of sent) {
        const offset = (rtp - ticks) >>> 0;
        const votes = (this.votes.get(offset) || 0) + 1;
        this.votes.set(offset, votes);
        if (votes >= OFFSET_VOTES && this.leads(offset, votes)) {
          this.rtpOffset = offset;
          this.votes.clear();
          return;
        }
      }
    }
  }

  leads(offset, votes) {
    for (const [other, otherVotes] of this.votes) {
      if (other !== offset && otherVotes > votes - OFFSET_LEAD) return false;
    }
    return true;
  }

  async report() {
    const stats = await this.connection.getStats();
    let inbound = null;
    let pair = null;
    const codecs = new Map();
    stats.forEach((entry) => {
      if (entry.type === 'inbound-rtp' && entry.kind === 'video') inbound = entry;
      if (entry.type === 'candidate-pair' && entry.nominated && entry.state === 'succeeded') pair = entry;
      if (entry.type === 'codec') codecs.set(entry.id, entry.mimeType);
    });
    const report = {
      [REPORT_FIELD.seconds]: (performance.now() - this.since) / 1000,
      [REPORT_FIELD.frames]: this.frames,
      [REPORT_FIELD.agesMs]: this.ages,
      [REPORT_FIELD.encoderAgesMs]: this.encoderAges,
      [REPORT_FIELD.stallsMs]: this.stalls,
      [REPORT_FIELD.packetsLost]: inbound?.packetsLost ?? 0,
      [REPORT_FIELD.nacks]: inbound?.nackCount ?? 0,
      [REPORT_FIELD.plis]: inbound?.pliCount ?? 0,
      [REPORT_FIELD.rttMs]: pair?.currentRoundTripTime === undefined ? null : pair.currentRoundTripTime * 1000,
      [REPORT_FIELD.codec]: codecs.get(inbound?.codecId) ?? null,
    };
    this.startReport();
    if (this.channel.readyState === 'open') this.channel.send(JSON.stringify({ report }));
  }

  close() {
    this.closed = true;
    clearInterval(this.pinger);
    clearInterval(this.reporter);
  }
}
