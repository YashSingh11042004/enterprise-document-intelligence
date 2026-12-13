/**
 * Enterprise Document Intelligence — TypeScript API Client
 *
 * Usage:
 *   const client = new DocumentIntelligenceClient({ baseUrl: 'http://localhost:8000' });
 *   const result = await client.extractText(file);
 */

import {
  ExtractionMode,
  HealthResponse,
  OutputFormat,
  PaginatedResponse,
  DocumentRecord,
  StructuredExtractionResult,
  TableExtractionResult,
  TextExtractionResult,
  UsageStats,
} from "./types.js";

export interface ClientConfig {
  baseUrl: string;
  apiKey?: string;
  timeoutMs?: number;
}

export class ApiError extends Error {
  constructor(
    public readonly status: number,
    public readonly detail: string
  ) {
    super(`API Error ${status}: ${detail}`);
    this.name = "ApiError";
  }
}

export class DocumentIntelligenceClient {
  private readonly baseUrl: string;
  private readonly headers: Record<string, string>;
  private readonly timeoutMs: number;

  constructor(config: ClientConfig) {
    this.baseUrl = config.baseUrl.replace(/\/$/, "");
    this.headers = { Accept: "application/json" };
    if (config.apiKey) {
      this.headers["X-API-Key"] = config.apiKey;
    }
    this.timeoutMs = config.timeoutMs ?? 60_000;
  }

  private async request<T>(
    method: string,
    path: string,
    body?: BodyInit,
    extraHeaders?: Record<string, string>
  ): Promise<T> {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), this.timeoutMs);

    try {
      const response = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers: { ...this.headers, ...extraHeaders },
        body,
        signal: controller.signal,
      });

      if (!response.ok) {
        const err = await response.json().catch(() => ({ detail: response.statusText }));
        throw new ApiError(response.status, err.detail ?? response.statusText);
      }

      return response.json() as Promise<T>;
    } finally {
      clearTimeout(timeout);
    }
  }

  private buildFormData(file: File | Blob, fields?: Record<string, string>): FormData {
    const fd = new FormData();
    fd.append("file", file);
    if (fields) {
      for (const [k, v] of Object.entries(fields)) {
        fd.append(k, v);
      }
    }
    return fd;
  }

  /** GET /health — System health and feature availability */
  async health(): Promise<HealthResponse> {
    return this.request<HealthResponse>("GET", "/health");
  }

  /** GET /stats — Usage statistics */
  async stats(): Promise<UsageStats> {
    return this.request<UsageStats>("GET", "/stats");
  }

  /** POST /extract/text — Extract raw text from PDF */
  async extractText(file: File | Blob): Promise<TextExtractionResult> {
    return this.request<TextExtractionResult>(
      "POST",
      "/extract/text",
      this.buildFormData(file)
    );
  }

  /** POST /extract/structured — Extract structured JSON from PDF */
  async extractStructured(
    file: File | Blob,
    options?: { mode?: ExtractionMode; customPrompt?: string }
  ): Promise<StructuredExtractionResult> {
    const fields: Record<string, string> = {
      mode: options?.mode ?? "auto",
    };
    if (options?.customPrompt) {
      fields.custom_prompt = options.customPrompt;
    }
    return this.request<StructuredExtractionResult>(
      "POST",
      "/extract/structured",
      this.buildFormData(file, fields)
    );
  }

  /** POST /extract/tables — Extract tables from PDF */
  async extractTables(
    file: File | Blob,
    outputFormat: OutputFormat = "json"
  ): Promise<TableExtractionResult> {
    return this.request<TableExtractionResult>(
      "POST",
      "/extract/tables",
      this.buildFormData(file, { output_format: outputFormat })
    );
  }

  /** POST /extract/keywords — Extract keywords and entities */
  async extractKeywords(file: File | Blob, topN = 20): Promise<unknown> {
    return this.request(
      "POST",
      "/extract/keywords",
      this.buildFormData(file, { top_n: String(topN) })
    );
  }

  /** GET /documents — List processed documents with pagination */
  async listDocuments(params?: {
    skip?: number;
    limit?: number;
    status?: string;
  }): Promise<PaginatedResponse<DocumentRecord>> {
    const qs = new URLSearchParams();
    if (params?.skip !== undefined) qs.set("skip", String(params.skip));
    if (params?.limit !== undefined) qs.set("limit", String(params.limit));
    if (params?.status) qs.set("status", params.status);
    const query = qs.toString() ? `?${qs}` : "";
    return this.request<PaginatedResponse<DocumentRecord>>("GET", `/documents${query}`);
  }

  /** GET /documents/:id — Get single document with job history */
  async getDocument(id: number): Promise<DocumentRecord> {
    return this.request<DocumentRecord>("GET", `/documents/${id}`);
  }

  /** DELETE /documents/:id — Delete document and all its jobs */
  async deleteDocument(id: number): Promise<{ message: string }> {
    return this.request<{ message: string }>("DELETE", `/documents/${id}`);
  }
}

/** Convenience factory */
export function createClient(baseUrl: string, apiKey?: string): DocumentIntelligenceClient {
  return new DocumentIntelligenceClient({ baseUrl, apiKey });
}
