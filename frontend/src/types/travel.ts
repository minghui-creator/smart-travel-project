export interface ClarificationQuestion {
  field: string;
  question: string;
  options: string[];
}

export interface DayOutline {
  day_index: number;
  date_str: string;
  weekday_cn: string;
  theme: string;
  focus_areas: string[];
  candidate_pois: string[];
  max_active_hours: number;
  notes: string;
}

export interface BudgetAllocation {
  intercity_transport_cny: number;
  accommodation_cny: number;
  tickets_cny: number;
  intra_city_transit_cny: number;
  dining_cny: number;
}

export interface TripOutline {
  title: string;
  destination: string;
  origin: string;
  days: number;
  start_date: string;
  pace: 'relaxed' | 'moderate' | 'intensive';
  budget_target_cny: number;
  budget_allocation: BudgetAllocation;
  daily_outlines: DayOutline[];
  planning_rationale: string;
}

export interface EvidenceItem {
  evidence_id: string;
  citation_index: number;
  source_type: 'amap_poi' | 'amap_route' | 'weather' | 'ticket' | 'rag_kb';
  source_name: string;
  title: string;
  snippet: string;
  structured_data: Record<string, unknown>;
  score: number;
  cached: boolean;
  degraded: boolean;
  url_or_ref: string;
}

export interface ConstraintViolation {
  code: string;
  severity: 'hard' | 'warning';
  day_index?: number | null;
  poi_name: string;
  message: string;
  expected: string;
  actual: string;
  suggested_fix: string;
}

export interface ValidationReport {
  passed: boolean;
  overall_score: number;
  constraint_satisfaction_rate: number;
  citation_accuracy_rate: number;
  ungrounded_poi_rate: number;
  total_estimated_cost_cny: number;
  budget_limit_cny: number;
  cost_breakdown: Record<string, number>;
  daily_active_minutes: Record<string, number>;
  pace_limit_minutes: number;
  checked_items_count: number;
  passed_items_count: number;
  violations: ConstraintViolation[];
  repair_action: string;
  repair_instructions: string;
}

export interface NodeTraceSpan {
  node: string;
  status: string;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd: number;
  cache_hits: number;
  detail: string;
  timestamp: string;
}

export interface InterruptPayload {
  interrupt_type: 'clarification' | 'outline_review';
  node: string;
  message: string;
  extracted_so_far?: Record<string, unknown>;
  questions?: ClarificationQuestion[];
  outline?: TripOutline;
}

export interface ChatTurnMessage {
  id: string;
  role: 'user' | 'assistant';
  kind: 'initial_query' | 'followup' | 'itinerary_report' | 'itinerary_update' | 'qa';
  content: string;
  timestamp: string;
}

export interface TripSessionSummary {
  thread_id: string;
  title: string;
  raw_query: string;
  destination: string;
  days: number;
  budget_cny: number | null;
  status: string;
  latest_checkpoint_id: string | null;
  constraint_passed: boolean | null;
  total_tokens: number;
  total_cost_usd: number;
  first_token_ms: number | null;
  total_latency_ms: number | null;
  updated_at: string;
}

export interface CheckpointItem {
  checkpoint_id: string;
  step: number;
  source: string;
  current_node: string;
  next_nodes: string[];
  created_at: string;
  has_interrupt: boolean;
  outline_title: string;
  validation_passed: boolean | null;
  total_cost_cny: number | null;
}

export interface SystemHealth {
  status: string;
  app_name: string;
  components: {
    llm: {
      configured: boolean;
      base_url: string;
      model: string;
      fast_model: string;
      masked_key: string;
    };
    amap_mcp: {
      configured: boolean;
      provider: string;
      masked_key: string;
    };
    agentic_rag: {
      kb_chunks: number;
      vector_store: string;
      embedding: string;
      reranker: string;
    };
    checkpointer: {
      backend: string;
    };
    cache: {
      backend: string;
      hits: number;
      misses: number;
      idempotent_hits: number;
    };
    langfuse: {
      active: boolean;
      host: string;
    };
  };
}
