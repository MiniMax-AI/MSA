/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega Attention for 20 requests per call.
#define ATTENTION_BATCH 20
#include "templates/attention_instance_b19_20.cuh"  // the 19 / 20-request device code (include_b19_20/)
