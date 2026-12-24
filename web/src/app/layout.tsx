import type { Metadata } from "next";
import { Inter } from "next/font/google";
import { headers } from "next/headers";
import type { ReactNode } from "react";
import "./globals.css";
import { ThemeProvider } from "@/components/ThemeProvider";
import { Banner } from "@/components/ui/Banner";
import { ToastProvider } from "@/components/ui/Interactive";

const inter = Inter({
  subsets: ["latin"],
  display: "swap",
  variable: "--font-inter",
});

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem("lendsense-theme");var d=window.matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";var r=(t==="light"||t==="dark")?t:d;document.documentElement.setAttribute("data-theme",r);document.documentElement.style.colorScheme=r;}catch(e){}})();`;

export const metadata: Metadata = {
  title: "LendSense Officer Portal",
  description:
    "Fictional underwriting prototype UI. Model outputs are advisory; human officers hold final decision authority.",
};

export default async function RootLayout({ children }: { children: ReactNode }) {
  // Reading request headers binds SSR responses to the per-request CSP nonce header
  const reqHeaders = await headers();
  const nonce = reqHeaders.get("x-nonce") ?? undefined;

  return (
    <html lang="en" className={inter.variable} suppressHydrationWarning>
      <head>
        <script nonce={nonce} dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className="min-h-screen bg-canvas text-primary antialiased font-sans">
        <ThemeProvider>
          <a
            href="#main-content"
            className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-accent focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-accent-fg"
          >
            Skip to main content
          </a>
          <Banner />
          <ToastProvider>{children}</ToastProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
