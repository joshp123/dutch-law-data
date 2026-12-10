variable "aws_region" {
  description = "AWS region for Batch, ECR, and S3 resources."
  type        = string
  default     = "eu-central-1"
}

variable "project_name" {
  description = "Prefix for resource naming and cost-allocation tags."
  type        = string
  default     = "dutch-law-embed"
}

variable "vpc_id" {
  description = "Optional VPC ID for AWS Batch compute. Uses the default VPC when null."
  type        = string
  default     = null
}

variable "subnet_ids" {
  description = "Optional subnet IDs for AWS Batch compute. Uses default VPC subnets when null."
  type        = list(string)
  default     = null
}

variable "max_vcpus" {
  description = "Maximum total vCPUs AWS Batch may scale to (4 vCPUs per g6.xlarge / g5.xlarge; 64 = up to 16 GPUs)."
  type        = number
  default     = 64

  validation {
    condition     = var.max_vcpus >= 4 && var.max_vcpus <= 1024
    error_message = "max_vcpus must be between 4 and 1024."
  }
}

variable "gpu_instance_types" {
  description = "Ordered list of GPU Spot instance types (g6.xlarge L4 primary, g5.xlarge A10G fallback)."
  type        = list(string)
  default     = ["g6.xlarge", "g5.xlarge"]
}

variable "spot_bid_percentage" {
  description = "Maximum Spot price as a percentage of On-Demand price (100 avoids artificial throttling)."
  type        = number
  default     = 100

  validation {
    condition     = var.spot_bid_percentage >= 1 && var.spot_bid_percentage <= 100
    error_message = "spot_bid_percentage must be between 1 and 100."
  }
}

variable "container_vcpus" {
  description = "vCPUs allocated to each GPU worker container."
  type        = number
  default     = 4
}

variable "container_memory_mb" {
  description = "Memory (MiB) allocated to each GPU worker container (g6.xlarge / g5.xlarge have 16 GiB host RAM)."
  type        = number
  default     = 14000
}

variable "job_timeout_seconds" {
  description = "Maximum runtime per array child attempt before AWS Batch terminates it."
  type        = number
  default     = 7200
}

variable "job_retry_attempts" {
  description = "Maximum automatic retry attempts per array child (handles Spot reclamations)."
  type        = number
  default     = 3

  validation {
    condition     = var.job_retry_attempts >= 1 && var.job_retry_attempts <= 10
    error_message = "job_retry_attempts must be between 1 and 10."
  }
}

variable "image_tag" {
  description = "Docker image tag pushed to the ECR worker repository."
  type        = string
  default     = "latest"
}

variable "default_model" {
  description = "Default model preset key passed via EMBED_MODEL in the job definition."
  type        = string
  default     = "harrier-0.6b"
}

variable "alert_email" {
  description = "Optional email for AWS Budgets spend alerts. Leave empty to skip creating budgets."
  type        = string
  default     = ""
}

variable "daily_budget_usd" {
  description = "Daily cost alert threshold in USD (used only when alert_email is set)."
  type        = number
  default     = 50
}

variable "monthly_budget_usd" {
  description = "Monthly cost alert threshold in USD (used only when alert_email is set)."
  type        = number
  default     = 150
}

variable "s3_force_destroy" {
  description = "Allow `tofu destroy` to delete the S3 bucket even if shards/embeddings remain inside."
  type        = bool
  default     = false
}

variable "ecr_force_delete" {
  description = "Allow `tofu destroy` to delete the ECR repository even if images remain inside."
  type        = bool
  default     = false
}
