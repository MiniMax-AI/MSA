/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The tensor-core mega kernel for 11 requests per call.
#define MEGA_ATTENTION_BATCH 11
#include "templates/mega_attention_instance.cuh"
