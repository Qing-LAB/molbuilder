/* time-ago.js — how long, and how long ago, said one way on every page
 * (`ui-contract.md` § 4).
 *
 * `timeSpan(seconds)`: a length of time, in the unit a person reads it in --
 * each unit until one and a half of the next (90 s, 90 min, 36 h), then days;
 * "" when there is no length.
 *
 * `timeAgo(epochSeconds)`: the age of a moment, that length and "ago" --
 * "just now" below 90 s, and past 30 days the date itself, which reads better
 * than a count of days; "" when there is no moment to age.  A moment ahead
 * of this clock (another machine's) is "just now".
 *
 * `measuredSeconds(seconds)`: a measured figure in seconds -- the seconds an
 * SCF iteration took -- as the number a person reads: whole seconds from
 * 100 up, else three significant figures; "" when there is no number.  The
 * caller says its unit (" s", " s/iter"), so the Run panel and the
 * trajectory's SCF line say one number for one figure.
 *
 * Exports (on window.molbuilder): `timeSpan`, `timeAgo`, `measuredSeconds`.
 */
(function (root) {
    "use strict";

    const MINUTE = 60, HOUR = 60 * MINUTE, DAY = 24 * HOUR, MONTH = 30 * DAY;

    function timeSpan(seconds) {
        const d = Number(seconds);
        if (seconds === null || seconds === undefined || !isFinite(d)) return "";
        if (d < 1.5 * MINUTE) return Math.round(Math.max(0, d)) + "s";
        if (d < 1.5 * HOUR) return Math.round(d / MINUTE) + "m";
        if (d < 1.5 * DAY) return Math.round(d / HOUR) + "h";
        return Math.round(d / DAY) + "d";
    }

    function timeAgo(epochSeconds) {
        if (!(epochSeconds > 0)) return "";
        const d = Math.max(0, Date.now() / 1000 - epochSeconds);
        if (d < 1.5 * MINUTE) return "just now";
        if (d < MONTH) return timeSpan(d) + " ago";
        return new Date(epochSeconds * 1000).toLocaleDateString();
    }

    function measuredSeconds(seconds) {
        const n = Number(seconds);
        if (seconds === null || seconds === undefined || seconds === ""
                || !isFinite(n)) return "";
        return String(n >= 100 ? Math.round(n) : +n.toPrecision(3));
    }

    root.molbuilder = root.molbuilder || {};
    root.molbuilder.timeSpan = timeSpan;
    root.molbuilder.timeAgo = timeAgo;
    root.molbuilder.measuredSeconds = measuredSeconds;
})(typeof window !== "undefined" ? window : this);
