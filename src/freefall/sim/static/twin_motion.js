'use strict';

// Presentation only. The control loop, readouts and hit testing use complete
// sensor snapshots. Never extrapolate a joint beyond its measured endpoint.
class TwinMotion {
  constructor() { this.reset({}); }

  reset(links) {
    this.start = this.end = links;
    this.duration = this.time = 0;
    this.tick = -1;
    this.samples = [];
    const points = Object.values(links).flat();
    // Keep the grid still as the TCP moves.
    this.center = [0,1,2].map(i => points.length ?
      (Math.min(...points.map(p => p[i])) + Math.max(...points.map(p => p[i]))) / 2 : 0);
    this.extent = Math.max(.6, ...points.map(p =>
      2 * Math.hypot(...p.map((v,i) => v - this.center[i]))));
  }

  at(now) {
    if (!this.duration || now >= this.time + this.duration) return this.end;
    const t = Math.max(0, (now - this.time) / this.duration);
    return Object.fromEntries(Object.entries(this.end).map(([id, pts]) => [
      id, pts.map((p,j) => p.map((x,k) => {
        const a = this.start[id][j][k];
        return a + t * (x - a);
      }))
    ]));
  }

  accept(links, tick, now, live, snap) {
    if (tick < this.tick) return;
    const ids = Object.keys(links);
    if (ids.length !== Object.keys(this.end).length ||
        ids.some(id => this.end[id]?.length !== links[id].length)) this.reset(links);
    this.tick = tick;
    if (live) {
      this.samples.push(now);
      while (this.samples[0] < now - 900) this.samples.shift();
    }
    const gap = now - this.time;
    const previous = this.at(now);
    if (snap) {
      this.duration = 0;
      this.samples = [];
    } else {
      // A camera snapshot often repeats the last substep. Don't restart a
      // transition on a duplicate, or play a backlog after a stalled tab.
      let delta = 0;
      for (const id of ids) links[id].forEach((p,j) => p.forEach((x,k) => {
        delta = Math.max(delta, Math.abs(x - this.end[id][j][k]));
      }));
      if (!delta) return;
      // Preserve a short lead-in on the first sample. Spread a burst
      // across refreshes, with a hard deadline after the last substep.
      const remaining = this.duration - gap;
      const first = !this.time || gap > 300;
      this.duration = delta > .12 ? 0 : first ? 24 :
        Math.min(76, Math.max(30, remaining, 1.5 * gap));
    }
    this.start = previous;
    this.end = links;
    this.time = now;
  }

  rate(now) {
    const s = this.samples;
    if (s.length < 3 || now - s[s.length-1] > 450) return 0;
    const span = s[s.length-1] - s[0];
    return span < 200 ? 0 : Math.round((s.length-1) * 1000 / span);
  }
}
