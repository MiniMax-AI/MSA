/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega Attention for 23 requests per call.
#define ATTENTION_BATCH 23
#include "templates/attention_instance_b21_23.cuh"  // the 21 .. 23-request device code (include_b21_23/)
