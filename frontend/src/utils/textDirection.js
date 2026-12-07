const RTL_LANG_CODES = new Set(["ar", "arc", "azb", "ckb", "dv", "fa", "he", "iw", "ku", "ps", "sd", "ug", "ur", "yi"]);
const LTR_LANG_CODES = new Set(["en", "hi", "mr", "ne", "bn", "pa", "gu", "ta", "te", "kn", "ml", "es", "fr", "de"]);

function isRtlCodePoint(cp) {
  return (
    (cp >= 0x0590 && cp <= 0x05ff) || // Hebrew
    (cp >= 0x0600 && cp <= 0x06ff) || // Arabic / Urdu
    (cp >= 0x0750 && cp <= 0x077f) || // Arabic Supplement
    (cp >= 0x08a0 && cp <= 0x08ff) || // Arabic Extended-A
    (cp >= 0xfb50 && cp <= 0xfdff) || // Arabic Presentation Forms-A
    (cp >= 0xfe70 && cp <= 0xfeff)    // Arabic Presentation Forms-B
  );
}

function isLtrCodePoint(cp) {
  return (
    (cp >= 0x0041 && cp <= 0x005a) || // A-Z
    (cp >= 0x0061 && cp <= 0x007a) || // a-z
    (cp >= 0x00c0 && cp <= 0x024f) || // Latin Extended
    (cp >= 0x0900 && cp <= 0x0d7f)    // Devanagari (Hindi) & Indic LTR scripts
  );
}

/**
 * Determine paragraph base direction ("ltr" | "rtl") using optional language metadata
 * first, or dominant strong script character count across the text.
 */
export function detectTextDirection(text, languageHint = null) {
  if (languageHint) {
    const code = String(languageHint).trim().toLowerCase().split(/[-_]/)[0];
    if (RTL_LANG_CODES.has(code)) return "rtl";
    if (LTR_LANG_CODES.has(code)) return "ltr";
  }

  const raw = String(text || "");
  if (!raw.trim()) return "ltr";

  let rtlCount = 0;
  let ltrCount = 0;
  for (const ch of raw) {
    const cp = ch.codePointAt(0);
    if (isRtlCodePoint(cp)) {
      rtlCount += 1;
    } else if (isLtrCodePoint(cp)) {
      ltrCount += 1;
    }
  }

  if (rtlCount === 0) return "ltr";
  if (ltrCount === 0) return "rtl";

  // Mixed-language: choose RTL only when RTL script is clearly dominant.
  return rtlCount > ltrCount ? "rtl" : "ltr";
}
