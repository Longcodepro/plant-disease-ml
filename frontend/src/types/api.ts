export type NavTab = "diagnose" | "batch" | "monitor";

export interface HealthApiResponse {
  status: string;
  model_loaded: boolean;
  model_version: string;
}

export interface ModelInfoApiResponse {
  model_name: string;
  model_version: string;
  backend_type: string;
  architecture: string;
  num_classes: number;
  val_macro_f1: number;
  val_accuracy: number;
  test_accuracy: number;
  model_size_mb: number;
  device: string;
  providers: string[];
  xai_method: string;
  confidence_threshold: number;
}

export interface SampleItem {
  filename: string;
  plant: string;
  condition: string;
  is_healthy: boolean;
  url: string;
}

export interface SamplesApiResponse {
  count: number;
  samples: SampleItem[];
}

export interface TopPrediction {
  class_name: string;
  plant: string;
  condition: string;
  confidence: number;
}

export interface Advisory {
  severity: "none" | "medium" | "high";
  summary: string;
  treatment: string[];
  prevention: string[];
}

export interface OutdoorLeafItem {
  leaf_id: number;
  yolo_conf: number;
  area_px: number;
  sharpness: number;
  raw_weight: number;
  norm_weight_pct: number;
  pred_class: string;
  pred_crop: string;
  pred_disease: string;
  is_healthy: boolean;
  confidence_pct: number;
  crop_b64: string | null;
  xai_b64: string | null;
}

export interface OutdoorDetails {
  used_fallback_full_image: boolean;
  num_leaves: number;
  diseased_leaves: number;
  healthy_leaves: number;
  selected_crop_filter: string;
  voting_formula: string;
  leaves: OutdoorLeafItem[];
}

export interface PredictApiResponse {
  predicted_class: string;
  plant: string;
  condition: string;
  is_healthy: boolean;
  confidence: number;
  top_3: TopPrediction[];
  is_uncertain: boolean;
  warning: string | null;
  cache_hit: boolean;
  inference_time_ms: number;
  explain_time_ms: number | null;
  xai_method: string | null;
  original_image_base64: string | null;
  heatmap_only_base64: string | null;
  heatmap_overlay_base64: string | null;
  advisory: Advisory;
  model_version: string;
  outdoor_details?: OutdoorDetails;
}

export interface BatchResultItem {
  filename: string;
  predicted_class: string;
  plant: string;
  condition: string;
  is_healthy: boolean;
  confidence: number;
  top_3: TopPrediction[];
  is_uncertain: boolean;
  warning: string | null;
  advisory: Advisory;
}

export interface BatchApiResponse {
  count: number;
  total_inference_time_ms: number;
  avg_time_per_image_ms: number;
  model_version: string;
  results: BatchResultItem[];
}

export interface MetricsHistoryItem {
  timestamp: string;
  latency_ms: number;
  confidence: number;
  predicted_class: string;
  plant: string;
  condition: string;
  cache_hit: boolean;
  is_uncertain: boolean;
}

export interface MetricsApiResponse {
  uptime_seconds: number;
  model_version: string;
  backend_type: string;
  total_requests: number;
  total_images_predicted: number;
  cache_hits: number;
  cache_hit_rate: number;
  uncertain_count: number;
  uncertain_rate: number;
  latency_ms: {
    avg: number;
    p50: number;
    p95: number;
    min: number;
    max: number;
  };
  top_predicted_classes: Record<string, number>;
  history: MetricsHistoryItem[];
}
