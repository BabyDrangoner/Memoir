// A frame is one recorded viewpoint visit. Other panels can subscribe to this
// same clock, including when a tour revisits a viewpoint.
export class Playback extends EventTarget {
  constructor() {
    super();
    this.episode = null;
    this.index = 0;
    this.speed = 1;
    this.playing = false;
  }

  emit() { this.dispatchEvent(new Event('change')); }

  load(episode) {
    this.stopClock();
    this.episode = episode;
    this.index = 0;
    this.emit();
  }

  get last() { return (this.episode?.steps.length ?? 1) - 1; }

  stopClock() {
    clearInterval(this.timer);
    this.playing = false;
  }

  seek(index) {
    this.stopClock();
    this.index = Math.max(0, Math.min(this.last, index));
    this.emit();
  }

  toggle() {
    if (this.playing) return this.seek(this.index);
    if (!this.last) return;
    if (this.index === this.last) this.index = 0;
    this.playing = true;
    this.startClock();
    this.emit();
  }

  setSpeed(speed) {
    this.speed = speed;
    if (this.playing) this.startClock();
  }

  startClock() {
    clearInterval(this.timer);
    this.timer = setInterval(() => {
      this.index++;
      if (this.index >= this.last) this.stopClock();
      this.emit();
    }, 1000 / this.speed);
  }
}
