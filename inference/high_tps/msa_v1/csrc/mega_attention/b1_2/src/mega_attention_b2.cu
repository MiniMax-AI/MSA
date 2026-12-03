/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The mega kernel for two requests per call.
#define MEGA_ATTENTION_BATCH 2
#include "templates/mega_attention_instance_b2.cuh"
