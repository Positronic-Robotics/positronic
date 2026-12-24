/**
 * WebXR Video Player class that displays a video stream on a plane in AR
 */

import { WebRTCVideo } from './webrtc-video.js';

// How the plane shows the video: as it is, as it is for a view with no task, with black clear so that only bright parts
// float over the room, or not at all
export const PANEL_MODE = { ON_BLACK: 'on_black', NO_TASK: 'no_task', CLEAR_BLACK: 'clear_black', HIDDEN: 'hidden' };
const PANEL_CYCLE = [PANEL_MODE.ON_BLACK, PANEL_MODE.NO_TASK, PANEL_MODE.CLEAR_BLACK, PANEL_MODE.HIDDEN];
// The plane stands this far from the head, and its width spans this angle at the head
const PANEL_DISTANCE_M = 2;
const PANEL_WIDTH_DEG = 50;

export class WebXRVideoPlayer {
    // The width and the height in meters of the plane for a video of `aspect` (width over height)
    static #panelSize(aspect) {
        const width = 2 * PANEL_DISTANCE_M * Math.tan(PANEL_WIDTH_DEG * Math.PI / 360);
        return { width, height: width / aspect };
    }

    // The place of the plane in front of `head` (an `XRRigidTransform`, or its `position` and `orientation`), at the yaw
    // of the head and turned to the head, with its top edge level. With no `tiltDeg` it is on the line of view of the
    // head, else `tiltDeg` below the horizontal
    static #panelInFront(head, tiltDeg = null) {
        const { x, y, z, w } = head.orientation;
        // The third and the first column of the rotation matrix. The view looks along minus the third column
        const view = { x: 2 * (x * z + w * y), y: 2 * (y * z - w * x), z: 1 - 2 * (x * x + y * y) };
        const right = { x: 1 - 2 * (y * y + z * z), z: 2 * (x * z - w * y) };
        const level = Math.hypot(view.x, view.z);
        // A head that looks straight up or down has no horizontal direction of view: its right side gives the turn
        const yaw = level > 1e-6 ? Math.atan2(view.x, view.z) : Math.atan2(-right.z, right.x);
        const pitch = tiltDeg === null ? Math.atan2(-view.y, level) : -tiltDeg * Math.PI / 180;
        // The unit vector from the plane to the head
        const back = { x: Math.cos(pitch) * Math.sin(yaw), y: -Math.sin(pitch), z: Math.cos(pitch) * Math.cos(yaw) };
        const [cy, sy, cp, sp] = [Math.cos(yaw / 2), Math.sin(yaw / 2), Math.cos(pitch / 2), Math.sin(pitch / 2)];
        return {
            position: {
                x: head.position.x - PANEL_DISTANCE_M * back.x,
                y: head.position.y - PANEL_DISTANCE_M * back.y,
                z: head.position.z - PANEL_DISTANCE_M * back.z,
            },
            // The turn by `yaw` about the vertical, after the turn by `pitch` about the horizontal
            orientation: { x: cy * sp, y: sy * cp, z: -sy * sp, w: cy * cp },
        };
    }

    constructor() {
        this.videoTexture = null;
        this.videoMaterial = null;
        this.videoPlane = null;
        this.videoGroup = null;
        // The notice over the plane and the text that it shows, or null for no notice
        this.notice = null;
        this.noticeText = null;
        this.video = null;
        this.rtc = null;
        this.scene = null;
        // Whether the plane has its place in the room. The next `update` places a plane with no place
        this.placed = false;
        // The reference space that the plane follows
        this.originSpace = null;
        // The stereo layout of the video and its camera (see `setStereo`), and the tilt of the stereo panel in degrees
        this.stereo = null;
        this.camera = null;
        this.tiltDeg = null;
        // The planes of a stereo video: each eye, and the remaining columns at the right
        this.leftEye = null;
        this.rightEye = null;
        this.rest = null;
        // The `#stereoPlanes` that the planes show, or null for one plane with the whole video
        this.planes = null;
        // Half the vector from the left eye to the right eye of the head at the last place of the plane, in the frame
        // of the plane
        this.halfEyes = { x: 0, y: 0, z: 0 };
    }

    // `signaling` carries the WebRTC setup messages of the video (`SocketSignaling` of core.js), and the video connection
    // carries the controller messages of `controllerChannel` (`ControllerChannel` of core.js)
    async init(scene, signaling, controllerChannel) {
        console.log("Initializing WebXRVideoPlayer");
        this.scene = scene;

        // The WebRTC track plays in this element, and the plane shows it
        this.video = document.createElement('video');
        this.video.muted = true;
        this.video.playsInline = true;
        this.videoTexture = new THREE.VideoTexture(this.video);
        this.videoMaterial = new THREE.ShaderMaterial({
            uniforms: {
                map: { value: this.videoTexture },
                blueBoost: { value: 1.0 },
                contrast: { value: 1.0 },  // 1.0 is normal, >1.0 increases contrast
                // 1.0 shows black as clear: text on black floats over the room
                clearBlack: { value: 0.0 }
            },
            vertexShader: `
                varying vec2 vUv;
                void main() {
                    vUv = uv;
                    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
                }
            `,
            fragmentShader: `
                uniform sampler2D map;
                uniform float blueBoost;
                uniform float contrast;
                uniform float clearBlack;
                varying vec2 vUv;
                void main() {
                    vec4 texColor = texture2D(map, vUv);
                    // Apply contrast adjustment
                    texColor.rgb = (texColor.rgb - 0.5) * contrast + 0.5;
                    // Boost blue channel
                    texColor.b = min(1.0, texColor.b * blueBoost);
                    // Clamp final colors to valid range
                    texColor.rgb = clamp(texColor.rgb, 0.0, 1.0);
                    float brightest = max(texColor.r, max(texColor.g, texColor.b));
                    if (clearBlack > 0.5 && brightest < 0.15) {
                        texColor.a = 0.0;
                    }
                    gl_FragColor = texColor;
                }
            `,
            side: THREE.DoubleSide,
            transparent: true,
        });

        // A plane of a fixed width, whose height follows the aspect of the video (see fitPlane)
        this.videoPlane = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.videoMaterial);
        const { width, height } = WebXRVideoPlayer.#panelSize(4 / 3);
        this.videoPlane.scale.set(width, height, 1);

        // In an XR session, three.js draws layer 1 only to the left eye and layer 2 only to the right eye
        const LEFT_EYE_LAYER = 1;
        const RIGHT_EYE_LAYER = 2;
        const plane = (layer) => {
            const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), this.videoMaterial);
            mesh.layers.set(layer);
            return mesh;
        };
        this.leftEye = plane(LEFT_EYE_LAYER);
        this.rightEye = plane(RIGHT_EYE_LAYER);
        this.rest = plane(0);

        // Create a group to hold the video planes
        this.videoGroup = new THREE.Group();
        this.videoGroup.add(this.videoPlane, this.leftEye, this.rightEye, this.rest);
        this.scene.add(this.videoGroup);
        this.mode = PANEL_MODE.ON_BLACK;
        this.applyMode();

        this.video.addEventListener('resize', () => this.fitPlane());
        this.rtc = new WebRTCVideo(signaling, this.video, controllerChannel);
    }

    // The eye planes and their video columns for the layout `stereo` (see `setStereo`), or null for one plane, as for a
    // video narrower than two eyes
    static #stereoPlanes(stereo, videoWidth, videoHeight) {
        if (stereo === null || videoHeight === 0) return null;
        const eyeColumns = videoHeight * stereo.eyeWidth / stereo.eyeHeight;
        if (2 * eyeColumns > videoWidth + 1) return null;
        const width = 2 * PANEL_DISTANCE_M * Math.tan(stereo.hfovDeg * Math.PI / 360);
        const height = width * stereo.eyeHeight / stereo.eyeWidth;
        const eye = Math.min(eyeColumns / videoWidth, 0.5);
        return {
            width, height,
            left: [0, eye], right: [eye, 2 * eye], rest: [2 * eye, 1],
            restWidth: height * Math.max(videoWidth - 2 * eyeColumns, 0) / videoHeight,
        };
    }

    // Show the columns `from` to `to` of the video, as fractions of its width, on the plane of `mesh`
    static #showColumns(mesh, from, to) {
        const uv = mesh.geometry.attributes.uv;
        for (let i = 0; i < uv.count; i++) uv.setX(i, i % 2 === 0 ? from : to);
        uv.needsUpdate = true;
    }

    fitPlane() {
        const { videoWidth, videoHeight } = this.video;
        if (videoHeight === 0) return;
        const planes = WebXRVideoPlayer.#stereoPlanes(this.stereo, videoWidth, videoHeight);
        this.planes = planes;
        this.applyMode();
        if (planes === null) {
            const { width, height } = WebXRVideoPlayer.#panelSize(videoWidth / videoHeight);
            this.videoPlane.scale.set(width, height, 1);
            return;
        }
        WebXRVideoPlayer.#showColumns(this.leftEye, ...planes.left);
        WebXRVideoPlayer.#showColumns(this.rightEye, ...planes.right);
        WebXRVideoPlayer.#showColumns(this.rest, ...planes.rest);
        this.leftEye.scale.set(planes.width, planes.height, 1);
        this.rightEye.scale.set(planes.width, planes.height, 1);
        if (planes.restWidth > 0) this.rest.scale.set(planes.restWidth, planes.height, 1);
        this.#placeEyes();
    }

    // Each eye plane is moved from the centre as its eye is moved from the middle of the eyes, so the rays of the two
    // eyes to a pixel and its pair are parallel, and a point at infinity shows at infinity. The rest is beside the right
    // eye plane
    #placeEyes() {
        const { x, y, z } = this.halfEyes;
        this.leftEye.position.set(-x, -y, -z);
        this.rightEye.position.set(x, y, z);
        if (this.planes !== null) this.rest.position.set(x + (this.planes.width + this.planes.restWidth) / 2, y, z);
        this.#placeNotice();
    }

    // The key prefix of the tilt that `localStorage` keeps for each camera
    static #TILT_KEY = 'stereoTiltDeg:';
    // A stereo panel is this far below the horizontal, or at the pitch of the camera where that is less
    static #DEFAULT_TILT_DEG = 20;

    // The tilt that `localStorage` keeps for `camera`, within 0 to `pitchDeg`, or the default
    static #storedTilt(camera, pitchDeg) {
        const stored = Number.parseFloat(globalThis.localStorage?.getItem(WebXRVideoPlayer.#TILT_KEY + camera) ?? '');
        const tilt = Number.isFinite(stored) ? stored : WebXRVideoPlayer.#DEFAULT_TILT_DEG;
        return Math.min(Math.max(tilt, 0), pitchDeg);
    }

    // Show the video of `camera` as left eye, right eye and rest side by side, or as one plane for a null `stereo`.
    // `stereo` holds one eye's `eyeWidth`, `eyeHeight` (pixels) and `hfovDeg`, and the camera's `pitchDeg` down.
    // A new layout or stereo camera places the panel again; a switch between mono cameras keeps its place
    setStereo(stereo, camera) {
        const stereoCamera = stereo === null ? null : camera;
        if (JSON.stringify([stereo, stereoCamera]) === JSON.stringify([this.stereo, this.camera])) return;
        this.stereo = stereo;
        this.camera = stereoCamera;
        this.tiltDeg = stereo === null ? null : WebXRVideoPlayer.#storedTilt(camera, stereo.pitchDeg);
        this.fitPlane();
        this.recenter();
    }

    // One step of the tilt of a stereo panel
    static #TILT_STEP_DEG = 5;

    // Tilt the stereo panel by `steps` of #TILT_STEP_DEG further down, within 0 to the camera pitch, keep the tilt for
    // the camera, and place the panel again
    tilt(steps) {
        if (this.stereo === null) return;
        const tiltDeg = this.tiltDeg + steps * WebXRVideoPlayer.#TILT_STEP_DEG;
        this.tiltDeg = Math.min(Math.max(tiltDeg, 0), this.stereo.pitchDeg);
        globalThis.localStorage?.setItem(WebXRVideoPlayer.#TILT_KEY + this.camera, String(this.tiltDeg));
        this.recenter();
    }

    // Place the plane in front of the head at the next `update`
    recenter() {
        this.placed = false;
    }

    // `refSpace` is the reference space of this frame. A new space, and a reset of the space, which a recenter of the
    // headset makes, place the plane again
    followOrigin(refSpace) {
        if (refSpace === this.originSpace) return;
        this.originSpace = refSpace;
        refSpace.addEventListener('reset', () => this.recenter());
        this.recenter();
    }

    // Half the vector from the left eye to the right eye of `views` (the views of an `XRViewerPose`), turned into the
    // frame of `orientation`, or a zero vector for views with no pair of eyes
    static #halfEyes(views, orientation) {
        const eye = side => views.find(view => view.eye === side)?.transform.position;
        const [left, right] = [eye('left'), eye('right')];
        if (left === undefined || right === undefined) return { x: 0, y: 0, z: 0 };
        const v = { x: (right.x - left.x) / 2, y: (right.y - left.y) / 2, z: (right.z - left.z) / 2 };
        // The turn of `v` by the inverse of `orientation`: v + w t + u x t, with t = 2 u x v and u = -(x, y, z)
        const u = { x: -orientation.x, y: -orientation.y, z: -orientation.z };
        const cross = (a, b) => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
        const c = cross(u, v);
        const t = { x: 2 * c.x, y: 2 * c.y, z: 2 * c.z };
        const ut = cross(u, t);
        const w = orientation.w;
        return { x: v.x + w * t.x + ut.x, y: v.y + w * t.y + ut.y, z: v.z + w * t.z + ut.z };
    }

    // `head` is the `XRViewerPose` of this frame. The plane keeps its place in the room until a recenter
    update(head) {
        if (!this.videoGroup || this.placed) return;
        const { position, orientation } = WebXRVideoPlayer.#panelInFront(head.transform, this.tiltDeg);
        this.videoGroup.position.set(position.x, position.y, position.z);
        this.videoGroup.quaternion.set(orientation.x, orientation.y, orientation.z, orientation.w);
        this.halfEyes = WebXRVideoPlayer.#halfEyes(head.views, orientation);
        this.#placeEyes();
        this.placed = true;
    }

    // Place the plane from the head in `frame`, in the reference space that three.js (`xr`, `renderer.xr`) draws in.
    // Until three.js presents a session, its space is null or the space of an earlier session
    placeInFrame(xr, frame) {
        if (!xr.isPresenting) return;
        const space = xr.getReferenceSpace();
        this.followOrigin(space);
        const head = frame.getViewerPose(space);
        if (head) this.update(head);
    }

    // Each eye image carries the same prompt at the top. A side camera carries no prompt.
    displayedPrompt(eyes) {
        if (!this.placed || !this.videoGroup.visible || this.mode === PANEL_MODE.HIDDEN || this.notice?.visible) return null;
        const planes = this.planes === null ? [this.videoPlane] : [this.leftEye, this.rightEye];
        const point = new THREE.Vector3();
        // A wrapped reason can reach the lower edge. Require a complete image in one rendered eye.
        const inView = planes.some(plane => plane.visible && eyes.some(eye => {
            if (!plane.layers.test(eye.layers)) return false;
            const visible = (x, y) => {
                point.set(x, y, 0).applyMatrix4(plane.matrixWorld).project(eye);
                return Math.max(Math.abs(point.x), Math.abs(point.y), Math.abs(point.z)) <= 1;
            };
            return visible(-0.5, 0.5) && visible(0.5, 0.5) && visible(-0.5, -0.5) && visible(0.5, -0.5);
        }));
        return inView ? this.rtc?.timing?.shownButtonView ?? null : null;
    }

    // A hidden plane keeps its group, so the notice shows in each mode
    applyMode() {
        if (!this.videoGroup) return;
        const shown = this.mode !== PANEL_MODE.HIDDEN;
        this.videoPlane.visible = shown && this.planes === null;
        this.leftEye.visible = this.rightEye.visible = shown && this.planes !== null;
        this.rest.visible = shown && this.planes !== null && this.planes.restWidth > 0;
        this.videoMaterial.uniforms.clearBlack.value = this.mode === PANEL_MODE.CLEAR_BLACK ? 1.0 : 0.0;
    }

    // The notice is this far in front of the nearest plane
    static #NOTICE_AHEAD_M = 0.01;

    // A plane in front of the video plane, with a canvas of 800 px a meter. `#placeNotice` gives its depth
    static #noticeMesh() {
        const [width, height, pxPerM] = [1.4, 0.35, 800];
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(width * pxPerM);
        canvas.height = Math.round(height * pxPerM);
        const material = new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(canvas) });
        return new THREE.Mesh(new THREE.PlaneGeometry(width, height), material);
    }

    // The notice in front of each plane, also of an eye plane that the eye offset moves forward
    #placeNotice() {
        if (this.notice !== null) this.notice.position.z = Math.abs(this.halfEyes.z) + WebXRVideoPlayer.#NOTICE_AHEAD_M;
    }

    // Draw `text` on the canvas of `texture`: dark text on yellow, as the notices of the page, with a line break before
    // each word that does not fit
    static #drawNotice(texture, text) {
        const [fontPx, paddingPx] = [48, 40];
        const canvas = texture.image;
        const context = canvas.getContext('2d');
        context.fillStyle = '#fff1c2';
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.font = `600 ${fontPx}px system-ui, sans-serif`;
        const lines = [];
        for (const word of text.trim().split(/\s+/)) {
            const line = lines.length ? `${lines.at(-1)} ${word}` : word;
            if (lines.length && context.measureText(line).width <= canvas.width - 2 * paddingPx) {
                lines[lines.length - 1] = line;
            } else {
                lines.push(word);
            }
        }
        const lineHeight = fontPx * 1.3;
        const top = (canvas.height - lines.length * lineHeight) / 2;
        context.fillStyle = '#5c3d00';
        context.textBaseline = 'middle';
        lines.forEach((line, index) => context.fillText(line, paddingPx, top + (index + 0.5) * lineHeight));
        texture.needsUpdate = true;
    }

    // Show `text` in a notice over the plane, or no notice for null
    showNotice(text) {
        if (!this.videoGroup || text === this.noticeText) return;
        this.noticeText = text;
        if (this.notice === null) {
            this.notice = WebXRVideoPlayer.#noticeMesh();
            this.videoGroup.add(this.notice);
            this.#placeNotice();
        }
        this.notice.visible = text !== null;
        if (text !== null) WebXRVideoPlayer.#drawNotice(this.notice.material.map, text);
    }

    // The next mode in PANEL_CYCLE: on black, on black with no task, with black clear, hidden, and on black again.
    // Returns the new mode
    cycleMode() {
        this.mode = PANEL_CYCLE[(PANEL_CYCLE.indexOf(this.mode) + 1) % PANEL_CYCLE.length];
        this.applyMode();
        return this.mode;
    }

    show() {
        if (this.videoGroup) {
            console.log("Showing video plane");
            this.videoGroup.visible = true;
        }
    }

    hide() {
        if (this.videoGroup) {
            console.log("Hiding video plane");
            this.videoGroup.visible = false;
        }
    }

    dispose() {
        if (this.rtc) {
            this.rtc.close();
        }
        if (this.videoTexture) {
            this.videoTexture.dispose();
        }
        if (this.videoMaterial) {
            this.videoMaterial.dispose();
        }
        for (const mesh of [this.videoPlane, this.leftEye, this.rightEye, this.rest]) {
            if (mesh) mesh.geometry.dispose();
        }
        if (this.videoGroup && this.scene) {
            this.scene.remove(this.videoGroup);
        }
    }
}
