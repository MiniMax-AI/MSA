/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega Attention for 17 requests per call.
#define ATTENTION_BATCH 17
#include "templates/attention_instance_b17_18.cuh"  // the 17 / 18-request device code (include_b17_18/)
