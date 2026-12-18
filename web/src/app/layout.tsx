import type { Metadata } from "next";
import { headers } from "next/headers";
import type { ReactNode } from "react";
import "./globals.css";
import { Banner } from "@/components/ui/Banner";
import { ToastProvider } from "@/components/ui/Interactive";

export const metadata: Metadata = {
  title: "LendSense Officer Portal",
  description:
    "Fictional underwriting prototype UI. Model outputs are advisory; human officers hold final decision authority.",
};

export default async function RootLayout({ children }: { children: ReactNode }) {
  // Reading request headers binds SSR responses to the per-request CSP nonce header
  const reqHeaders = await headers();
  void reqHeaders.get("x-nonce");

  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased">
        <a
          href="#main-content"
          className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-blue-700 focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-white"
        >
          Skip to main content
        </a>
        <Banner />
        <ToastProvider>{children}</ToastProvider>
      </body>
    </html>
  );
}
