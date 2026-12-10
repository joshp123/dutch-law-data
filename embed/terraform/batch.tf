resource "aws_security_group" "batch" {
  name        = "${var.project_name}-batch-sg"
  description = "Egress-only security group for AWS Batch GPU Spot workers."
  vpc_id      = local.vpc_id

  egress {
    description = "Allow outbound HTTPS for ECR, S3, CloudWatch, and Hugging Face Hub."
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_cloudwatch_log_group" "batch" {
  name              = "/aws/batch/${var.project_name}"
  retention_in_days = 7
}

resource "aws_batch_compute_environment" "gpu_spot" {
  compute_environment_name_prefix = "${var.project_name}-gpu-spot-"
  type                            = "MANAGED"
  state                           = "ENABLED"
  service_role                    = aws_iam_role.batch_service.arn

  compute_resources {
    type                = "SPOT"
    allocation_strategy = "SPOT_PRICE_CAPACITY_OPTIMIZED"
    bid_percentage      = var.spot_bid_percentage

    min_vcpus     = 0
    desired_vcpus = 0
    max_vcpus     = var.max_vcpus

    instance_type      = var.gpu_instance_types
    instance_role      = aws_iam_instance_profile.ecs_instance.arn
    subnets            = local.subnet_ids
    security_group_ids = [aws_security_group.batch.id]

    ec2_configuration {
      image_type = "ECS_AL2023_NVIDIA"
    }

    tags = {
      Project   = var.project_name
      ManagedBy = "opentofu"
    }
  }

  lifecycle {
    create_before_destroy = true
  }

  depends_on = [aws_iam_role_policy_attachment.batch_service]
}

resource "aws_batch_job_queue" "gpu_spot" {
  name     = "${var.project_name}-gpu-spot-queue"
  state    = "ENABLED"
  priority = 1

  compute_environment_order {
    order               = 1
    compute_environment = aws_batch_compute_environment.gpu_spot.arn
  }
}

resource "aws_batch_job_definition" "gpu_worker" {
  name                  = "${var.project_name}-gpu-worker"
  type                  = "container"
  platform_capabilities = ["EC2"]

  container_properties = jsonencode({
    image = "${aws_ecr_repository.worker.repository_url}:${var.image_tag}"

    resourceRequirements = [
      { type = "VCPU", value = tostring(var.container_vcpus) },
      { type = "MEMORY", value = tostring(var.container_memory_mb) },
      { type = "GPU", value = "1" },
    ]

    jobRoleArn = aws_iam_role.batch_job.arn

    environment = [
      { name = "EMBED_MODE", value = "s3" },
      { name = "EMBED_BACKEND", value = "local" },
      { name = "EMBED_MODEL", value = var.default_model },
      { name = "S3_BUCKET", value = aws_s3_bucket.data.id },
      { name = "AWS_DEFAULT_REGION", value = data.aws_region.current.name },
    ]

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"         = aws_cloudwatch_log_group.batch.name
        "awslogs-region"        = data.aws_region.current.name
        "awslogs-stream-prefix" = "gpu-worker"
      }
    }
  })

  retry_strategy {
    attempts = var.job_retry_attempts

    evaluate_on_exit {
      action           = "RETRY"
      on_status_reason = "Host EC2*"
    }

    evaluate_on_exit {
      action       = "RETRY"
      on_exit_code = "143"
    }
  }

  timeout {
    attempt_duration_seconds = var.job_timeout_seconds
  }
}
