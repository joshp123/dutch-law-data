output "aws_region" {
  description = "AWS region hosting the embedding stack."
  value       = data.aws_region.current.name
}

output "s3_bucket_name" {
  description = "Private S3 bucket for chunk shards, manifests, and Parquet embeddings."
  value       = aws_s3_bucket.data.id
}

output "s3_bucket_arn" {
  description = "ARN of the private S3 data bucket."
  value       = aws_s3_bucket.data.arn
}

output "ecr_repository_url" {
  description = "ECR repository URL for the GPU embedding worker image."
  value       = aws_ecr_repository.worker.repository_url
}

output "batch_job_queue_name" {
  description = "AWS Batch GPU Spot job queue name."
  value       = aws_batch_job_queue.gpu_spot.name
}

output "batch_job_definition_name" {
  description = "AWS Batch GPU worker job definition name."
  value       = aws_batch_job_definition.gpu_worker.name
}

output "cloudwatch_log_group_name" {
  description = "CloudWatch Log Group for GPU worker container logs (7-day retention)."
  value       = aws_cloudwatch_log_group.batch.name
}

output "docker_build_push_commands" {
  description = "Commands to build and push the CUDA 12.4 worker image to ECR."
  value       = <<-EOT
    aws ecr get-login-password --region ${data.aws_region.current.name} \
      | docker login --username AWS --password-stdin ${aws_ecr_repository.worker.repository_url}

    docker buildx build --platform linux/amd64 \
      --build-arg PRELOAD_MODEL=${var.default_model} \
      -f embed/Dockerfile \
      -t ${aws_ecr_repository.worker.repository_url}:${var.image_tag} \
      --push .
  EOT
}
