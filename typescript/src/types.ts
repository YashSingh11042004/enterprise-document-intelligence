/** Type definitions for Enterprise Document Intelligence API */

export interface HealthResponse {
  status: "ok" | "degraded" | "down";
  version: string;
  features: {
    pdf_extraction: boolean;
    table_extraction: boolean;
    keyword_extraction: boolean;
    anthropic_ai: boolean;
    aws_bedrock: boolean;
    local_mode: boolean;
    document_history: boolean;
  };
  usage: UsageStats;
}

export interface UsageStats {
  total_api_requests: number;
  total_documents_processed: number;
  total_extraction_jobs: number;
  successful_jobs: number;
  avg_processing_time_ms: number;
}

export interface TextExtractionResult {
  document_id: number;
  job_id: number;
  filename: string;
  page_count: number;
  text: string;
  metadata: DocumentMetadata;
  stats: TextStats;
  entities: EntityResult;
  keywords: KeywordEntry[];
  processing_time_ms: number;
}

export interface DocumentMetadata {
  title?: string;
  author?: string;
  subject?: string;
  creator?: string;
  page_count?: number;
}

export interface TextStats {
  char_count: number;
  word_count: number;
  unique_word_count: number;
  sentence_count: number;
  paragraph_count: number;
  avg_word_length: number;
  avg_sentence_length_words: number;
  readability_score: number;
  vocabulary_richness: number;
}

export interface EntityResult {
  emails: string[];
  urls: string[];
  dates: string[];
  monetary_values: string[];
  phone_numbers: string[];
  proper_nouns: string[];
}

export interface KeywordEntry {
  keyword: string;
  count: number;
  frequency: number;
}

export interface StructuredExtractionResult {
  document_id: number;
  job_id: number;
  filename: string;
  extracted_data: Record<string, unknown>;
  raw_text: string;
  model_used: string;
  processing_time_ms: number;
}

export interface TableExtractionResult {
  document_id: number;
  job_id: number;
  filename: string;
  table_count: number;
  tables: TableData[] | string;
  processing_time_ms: number;
}

export interface TableData {
  table_index: number;
  page: number;
  headers: string[];
  rows: string[][];
  row_count: number;
  col_count: number;
}

export interface DocumentRecord {
  id: number;
  filename: string;
  file_size_bytes: number;
  page_count: number;
  status: "pending" | "processing" | "completed" | "failed";
  created_at: string;
  metadata: DocumentMetadata;
}

export interface PaginatedResponse<T> {
  total: number;
  skip: number;
  limit: number;
  items: T[];
}

export type ExtractionMode = "auto" | "anthropic" | "bedrock" | "local";
export type OutputFormat = "json" | "markdown";
