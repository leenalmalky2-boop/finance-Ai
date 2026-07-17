import { Router } from "express";
import multer from "multer";
import { GoogleGenAI } from "@google/genai";
import { logger } from "../lib/logger";

const router = Router();

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 20 * 1024 * 1024 }, // 20 MB
});

// Print key fingerprint once at module load so we can verify which key is active
const _apiKey = process.env["GEMINI_API_KEY"];
if (!_apiKey) {
  logger.warn("GEMINI_API_KEY is NOT set in environment");
} else {
  logger.info(
    {
      keyLength: _apiKey.length,
      keyPrefix: _apiKey.substring(0, 6),
      keySuffix: _apiKey.slice(-4),
    },
    "GEMINI_API_KEY loaded",
  );
}

function getGemini(): GoogleGenAI {
  const apiKey = process.env["GEMINI_API_KEY"];
  if (!apiKey) {
    throw new Error("GEMINI_API_KEY environment variable is not set.");
  }
  return new GoogleGenAI({ apiKey });
}

const ANALYSIS_PROMPT = `أنت محلل مالي متخصص في عقود التمويل السعودية (المرابحة، الإجارة، التورق، تمويل السيارات، القروض الشخصية، إلخ).

افحص صورة الوثيقة المرفوعة بعناية واستخرج كل التفاصيل المالية الظاهرة.

⚠️ قاعدة اللغة الإلزامية: يجب أن تكون جميع القيم النصية في الرد باللغة العربية حصرًا، بغض النظر عن لغة الوثيقة الأصلية. إذا كانت الوثيقة بالإنجليزية أو أي لغة أخرى، حللها واستخرج المعلومات منها، ثم ترجم جميع النصوص إلى العربية في ردك.

أعد JSON صحيحًا فقط — بدون علامات markdown وبدون أي نص خارج كائن JSON:

{
  "score": <عدد صحيح من 0 إلى 100 يعكس مدى ملاءمة العرض للمقترض>,
  "rating": <"ممتاز" | "جيد" | "مقبول" | "ضعيف" بناءً على الدرجة>,
  "documentType": <نوع التمويل المحدد الذي تكتشفه، مثل "تمويل سيارة" أو "تمويل عقاري" أو "قرض شخصي" أو "مرابحة" أو "إجارة">,
  "summary": <جملتان إلى ثلاث جمل تلخص ما تقوله هذه الوثيقة تحديدًا — لا تستخدم نصًا عامًا>,
  "advantages": [<ثلاث مزايا ملموسة تظهر في هذه الوثيقة>],
  "risks": [<ثلاثة مخاطر أو مخاوف ملموسة ظاهرة في هذه الوثيقة>],
  "fees": [
    { "name": <اسم الرسوم كما في الوثيقة بالعربية>, "amount": <مبلغ الرسوم أو نسبتها>, "note": <شرح موجز بسطر واحد بالعربية> }
  ],
  "financialRows": [
    { "label": "القسط الشهري",      "value": <القيمة الدقيقة من الوثيقة، أو "غير محدد">, "highlight": true },
    { "label": "إجمالي التكلفة",    "value": <القيمة الدقيقة من الوثيقة، أو "غير محدد">, "highlight": false },
    { "label": "معدل الربح (APR)",  "value": <المعدل الدقيق من الوثيقة، أو "غير محدد">,  "highlight": false },
    { "label": "مدة التمويل",       "value": <المدة الدقيقة من الوثيقة، أو "غير محدد">,  "highlight": false }
  ],
  "recommendation": <جملتان إلى ثلاث جمل من النصائح المحددة والقابلة للتنفيذ بناءً على شروط هذه الوثيقة الفعلية>,
  "recommendationTitle": <عنوان قصير موجه نحو الإجراء، مثل "تفاوض على شروط السداد المبكر">
}

القواعد:
- يجب أن تأتي كل قيمة من الوثيقة الفعلية. لا تخترع أرقامًا غير ظاهرة في الصورة.
- إذا لم تكن القيمة مقروءة، استخدم "غير محدد".
- الدرجات: 80–100 = شروط ممتازة؛ 65–79 = جيدة؛ 50–64 = مقبولة؛ 0–49 = ضعيفة.
- أعد JSON خامًا فقط — بدون markdown وبدون أي نص خارج كائن JSON.
- جميع النصوص بالعربية بما فيها الملصقات والملاحظات والشروح.`;

// Models confirmed working with AQ. key format (verified via direct REST probe).
// gemini-2.x and gemini-2.5-flash/lite return 404 "no longer available to new users"
// or 429 quota-0 with AQ. keys. gemini-3.x series works fine.
const CANDIDATE_MODELS = [
  "gemini-3.5-flash",       // ✅ confirmed working
  "gemini-3.1-flash-lite",  // ✅ confirmed working
  "gemini-3-flash-preview", // ✅ confirmed working
];

router.post(
  "/analyze",
  upload.single("file"),
  async (req, res): Promise<void> => {
    if (!req.file) {
      res.status(400).json({ error: "No file uploaded." });
      return;
    }

    const { mimetype, buffer } = req.file;
    const supported = [
      "image/jpeg",
      "image/jpg",
      "image/png",
      "image/webp",
      "image/gif",
    ];

    if (!supported.includes(mimetype)) {
      res.status(400).json({
        error:
          "Please upload an image (JPEG, PNG, or WEBP) of your financing document.",
      });
      return;
    }

    let ai: GoogleGenAI;
    try {
      ai = getGemini();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Configuration error";
      logger.error({ err }, "Failed to initialise Gemini client");
      res.status(500).json({ error: msg });
      return;
    }

    const b64 = buffer.toString("base64");
    let lastError: unknown = null;

    for (const model of CANDIDATE_MODELS) {
      try {
        logger.info({ model, mimetype, fileSizeBytes: buffer.length }, "Calling Gemini API");

        const response = await ai.models.generateContent({
          model,
          contents: [
            {
              role: "user",
              parts: [
                { inlineData: { mimeType: mimetype, data: b64 } },
                { text: ANALYSIS_PROMPT },
              ],
            },
          ],
          config: {
            maxOutputTokens: 8192,
            responseMimeType: "application/json",
          },
        });

        const raw = response.text ?? "";
        logger.info({ model, rawLength: raw.length }, "Gemini response received");

        // Strip markdown fences if the model adds them despite responseMimeType
        const cleaned = raw.replace(/```json\s*/g, "").replace(/```\s*/g, "").trim();

        let analysis: unknown;
        try {
          analysis = JSON.parse(cleaned);
        } catch (parseErr) {
          logger.error({ model, raw, parseErr }, "Failed to parse Gemini JSON response");
          res.status(500).json({ error: "AI returned malformed JSON.", raw });
          return;
        }

        logger.info({ model }, "Analysis complete — returning result");
        res.json({ success: true, analysis });
        return;

      } catch (err: unknown) {
        lastError = err;

        // Log the FULL error so the user can see exactly what Gemini says
        let errDetail: unknown = err;
        if (err instanceof Error) {
          // @google/genai wraps API errors — try to pull out the full body
          const anyErr = err as Error & { status?: number; errorDetails?: unknown; cause?: unknown };
          errDetail = {
            name: err.name,
            message: err.message,
            status: anyErr.status,
            errorDetails: anyErr.errorDetails,
            cause: anyErr.cause,
            stack: err.stack,
          };
        }

        logger.error({ model, err: errDetail }, "Gemini API call failed");

        // Only fall through to the next model for quota / not-found errors
        const msg = err instanceof Error ? err.message : "";
        const isQuotaOrNotFound =
          msg.includes("429") ||
          msg.includes("quota") ||
          msg.includes("QUOTA") ||
          msg.includes("404") ||
          msg.includes("NOT_FOUND") ||
          msg.includes("no longer available") ||
          msg.includes("RESOURCE_EXHAUSTED");

        if (!isQuotaOrNotFound) break; // Non-retriable error — stop immediately
        logger.warn({ model }, "Model unavailable/quota exhausted — trying next model");
      }
    }

    // All models failed
    const finalMsg =
      lastError instanceof Error ? lastError.message : "All Gemini models failed";
    logger.error({ lastError }, "All candidate models exhausted");
    res.status(500).json({ error: finalMsg });
  },
);

export default router;
