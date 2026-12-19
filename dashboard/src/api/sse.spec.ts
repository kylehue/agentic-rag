import { describe, expect, it } from "vitest";
import { SseDecoder, parseSseData } from "./sse";

describe("SseDecoder", () => {
    it("decodes a single event with JSON data", () => {
        const decoder = new SseDecoder();
        const frames = decoder.push(
            'event: tool_call\ndata: {"name": "x", "arguments": {}}\n\n',
        );
        expect(frames).toEqual([
            { event: "tool_call", data: '{"name": "x", "arguments": {}}' },
        ]);
    });

    it("buffers partial data across chunk cuts", () => {
        const decoder = new SseDecoder();
        expect(decoder.push("event: a\nda")).toEqual([]);
        expect(decoder.push('ta: {"x":')).toEqual([]);
        const frames = decoder.push("1}\n\n");
        expect(frames).toEqual([{ event: "a", data: '{"x":1}' }]);
    });

    it("splits frames cut at any position", () => {
        const decoder = new SseDecoder();
        const stream =
            'event: one\ndata: {"n": 1}\n\nevent: two\ndata: {"n": 2}\n\n';
        const frames: unknown[] = [];
        for (let i = 0; i < stream.length; i++) {
            frames.push(...decoder.push(stream.slice(i, i + 1)));
        }
        expect(frames).toEqual([
            { event: "one", data: '{"n": 1}' },
            { event: "two", data: '{"n": 2}' },
        ]);
    });

    it("joins multi-line data payloads with newlines", () => {
        const decoder = new SseDecoder();
        const frames = decoder.push("event: x\ndata: line1\ndata: line2\n\n");
        expect(frames).toEqual([{ event: "x", data: "line1\nline2" }]);
    });

    it("ignores comments and metadata lines (id, retry)", () => {
        const decoder = new SseDecoder();
        const frames = decoder.push(
            ': keepalive\nid: 42\nretry: 3000\nevent: x\ndata: {"ok": true}\n\n',
        );
        expect(frames).toEqual([{ event: "x", data: '{"ok": true}' }]);
    });

    it("dispatches nothing for a keepalive comment on its own", () => {
        const decoder = new SseDecoder();
        expect(decoder.push(": keepalive\n\n")).toEqual([]);
        expect(decoder.push("event: x\n: ping\n\n")).toEqual([]);
        expect(decoder.push("event: y\ndata:\n\n")).toEqual([
            { event: "y", data: "" },
        ]);
    });

    it("decodes empty frames as no events", () => {
        const decoder = new SseDecoder();
        expect(decoder.push("\n\n\n")).toEqual([]);
    });

    it("defaults the event name to message when omitted", () => {
        const decoder = new SseDecoder();
        const frames = decoder.push('data: {"a": 1}\n\n');
        expect(frames).toEqual([{ event: "message", data: '{"a": 1}' }]);
    });

    it("accepts CRLF line endings", () => {
        const decoder = new SseDecoder();
        const frames = decoder.push('event: x\r\ndata: {"y": 2}\r\n\r\n');
        expect(frames).toEqual([{ event: "x", data: '{"y": 2}' }]);
    });

    it("drops a frame cut off when the stream closes", () => {
        const decoder = new SseDecoder();
        expect(decoder.push('event: answer\ndata: {"answer": "par')).toEqual(
            [],
        );
        expect(decoder.flush()).toEqual([]);
    });

    it("handles a CRLF split across two chunks", () => {
        const decoder = new SseDecoder();
        expect(decoder.push("event: a\r\ndata: 1\r")).toEqual([]);
        // The "\n" finishing the CRLF is not a blank line, so the frame is
        // still open until the real blank line.
        expect(decoder.push("\ndata: 2\r\n\r\n")).toEqual([
            { event: "a", data: "1\n2" },
        ]);
    });
});

describe("parseSseData", () => {
    it("parses JSON payloads", () => {
        expect(parseSseData('{"a": 1}')).toEqual({ a: 1 });
    });

    it("keeps non-JSON payloads as raw strings", () => {
        expect(parseSseData("plain text")).toBe("plain text");
    });
});
