import "@testing-library/jest-dom/vitest";
import { afterAll, afterEach, beforeAll, vi } from "vitest";
import { setupServer } from "msw/node";
import { cleanup } from "@testing-library/react";

// Workaround for vitest 5.1 + jsdom 31.3: keep window.Blob as jsdom's class while using
// Node's File + FormData so Vitest's makeCompatFormData skips its broken jsdom Blob symbol lookup.
if (typeof window !== "undefined") {
  const { File: NodeFile } = await import("node:buffer");
  const NativeFormData = (
    await new Request("http://localhost", {
      method: "POST",
      body: "a=1",
      headers: { "content-type": "application/x-www-form-urlencoded" },
    }).formData()
  ).constructor as typeof FormData;
  globalThis.File = NodeFile as unknown as typeof File;
  globalThis.FormData = NativeFormData;
}

export const server = setupServer();

export const FAKE_TIMER_OPTIONS = {
  toFake: ["setTimeout", "clearTimeout", "setInterval", "clearInterval", "Date"] as Array<
    "setTimeout" | "clearTimeout" | "setInterval" | "clearInterval" | "Date"
  >,
};

export async function flushMicrotasksAndIO(turns = 8): Promise<void> {
  for (let i = 0; i < turns; i++) {
    await new Promise<void>((resolve) => {
      setImmediate(resolve);
    });
  }
}

// Shared controllable navigation mock helpers for App Router components
export const mockRouter = {
  push: vi.fn(),
  replace: vi.fn(),
  refresh: vi.fn(),
  back: vi.fn(),
  forward: vi.fn(),
  prefetch: vi.fn(),
};

export let mockPathname = "/applications";
export let mockSearchParams = new URLSearchParams();

export function setMockNavigation(opts: { pathname?: string; search?: string }) {
  if (opts.pathname !== undefined) mockPathname = opts.pathname;
  if (opts.search !== undefined) mockSearchParams = new URLSearchParams(opts.search);
}

vi.mock("next/navigation", () => ({
  useRouter: () => mockRouter,
  usePathname: () => mockPathname,
  useSearchParams: () => mockSearchParams,
}));

beforeAll(() => {
  server.listen({ onUnhandledFrame: "error" });
});

afterEach(() => {
  server.resetHandlers();
  if (typeof document !== "undefined") {
    cleanup();
  }
  mockRouter.push.mockReset();
  mockRouter.replace.mockReset();
  mockRouter.refresh.mockReset();
  mockPathname = "/applications";
  mockSearchParams = new URLSearchParams();
  vi.useRealTimers();
});

afterAll(() => {
  server.close();
});
