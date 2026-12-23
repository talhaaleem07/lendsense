export const PASSWORD_MIN_LENGTH = 8;
export const PASSWORD_MAX_LENGTH = 12;
export const PASSWORD_REQUIRE_UPPERCASE = true;
export const PASSWORD_REQUIRE_SPECIAL = true;
export const PASSWORD_DENYLIST_ENABLED = true;
export const PASSWORD_SPECIAL_CHARS = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

export interface PasswordPolicyChecklist {
  lengthOk: boolean;
  hasUppercase: boolean;
  hasSpecial: boolean;
  noControlChars: boolean;
}

export function evaluatePasswordPolicy(password: string): PasswordPolicyChecklist {
  const noControlChars = !/[\x00-\x1f\x7f]/.test(password);
  const lengthOk =
    password.length >= PASSWORD_MIN_LENGTH && password.length <= PASSWORD_MAX_LENGTH;
  const hasUppercase = !PASSWORD_REQUIRE_UPPERCASE || /[A-Z]/.test(password);
  const hasSpecial =
    !PASSWORD_REQUIRE_SPECIAL ||
    Array.from(password).some((ch) => PASSWORD_SPECIAL_CHARS.includes(ch));

  return {
    lengthOk,
    hasUppercase,
    hasSpecial,
    noControlChars,
  };
}

export function isPasswordPolicySatisfied(password: string): boolean {
  const c = evaluatePasswordPolicy(password);
  return c.noControlChars && c.lengthOk && c.hasUppercase && c.hasSpecial;
}

export function mapPasswordPolicyErrorCode(code: string, fallback: string): string {
  switch (code) {
    case "too_short":
      return `Password must be at least ${PASSWORD_MIN_LENGTH} characters long.`;
    case "too_long":
      return `Password must not exceed ${PASSWORD_MAX_LENGTH} characters.`;
    case "missing_uppercase":
      return "Password must include at least one uppercase letter (A-Z).";
    case "missing_special":
      return "Password must include at least one special character.";
    case "common_password":
      return "Password is too common; choose a less predictable password.";
    case "invalid_format":
      return "Password contains invalid control characters.";
    default:
      return fallback;
  }
}
