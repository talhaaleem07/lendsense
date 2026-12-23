"use client";

import { useEffect, useState } from "react";
import { bffRequest } from "@/lib/client-api";
import { PublicConfigSchema, type PublicConfig } from "@/lib/schemas";
import {
  PASSWORD_DENYLIST_ENABLED,
  PASSWORD_MAX_LENGTH,
  PASSWORD_MIN_LENGTH,
  PASSWORD_REQUIRE_SPECIAL,
  PASSWORD_REQUIRE_UPPERCASE,
  PASSWORD_SPECIAL_CHARS,
} from "@/lib/password-policy";

export const DEFAULT_PUBLIC_CONFIG: PublicConfig = {
  deployment_mode: "demo",
  demo_mode: true,
  samples_enabled: true,
  max_upload_bytes: 2 * 1024 * 1024,
  max_pdf_pages: 3,
  min_pdf_text_chars: 30,
  password_policy: {
    min_length: PASSWORD_MIN_LENGTH,
    max_length: PASSWORD_MAX_LENGTH,
    require_uppercase: PASSWORD_REQUIRE_UPPERCASE,
    require_special: PASSWORD_REQUIRE_SPECIAL,
    denylist_enabled: PASSWORD_DENYLIST_ENABLED,
    special_chars: PASSWORD_SPECIAL_CHARS,
  },
  product_name: "LendSense",
  product_version: "0.21.0",
  visibility_scope: "all",
  min_input_coverage: 0,
  document_retention_days: 0,
  demo_hint: null,
};

export function usePublicConfig(overrideConfig?: PublicConfig): PublicConfig {
  const [config, setConfig] = useState<PublicConfig>(overrideConfig ?? DEFAULT_PUBLIC_CONFIG);

  useEffect(() => {
    if (overrideConfig) {
      return;
    }
    let active = true;
    bffRequest("/api/bff/config", {
      method: "GET",
      schema: PublicConfigSchema,
      contextCode: "public_config",
      onUnauthorized: () => {},
    })
      .then((res) => {
        if (active) {
          setConfig(res.data);
        }
      })
      .catch(() => {
        // Keep safe defaults if /config is unavailable or unmocked in unit tests
      });
    return () => {
      active = false;
    };
  }, [overrideConfig]);

  return overrideConfig ?? config;
}
