import type { LLMRequest } from '../types.js';

// Accessors and non-enumerable properties are valid typed inputs. Read them
// explicitly so ranking sees the same values that the response cache hashed.
export function copyRouting(routing: LLMRequest['routing']): LLMRequest['routing'] {
  if (!routing) return undefined;
  const { workload, source, confidence } = routing;
  return { workload, source, confidence };
}

export function copyRoutingRequirements(requirements: LLMRequest['routingRequirements']): LLMRequest['routingRequirements'] {
  if (!requirements) return undefined;
  const { vision, toolCalling, structuredOutput } = requirements;
  return { vision, toolCalling, structuredOutput };
}

/**
 * The requirements a caller stated beyond what the request's own content implies.
 * Canonical normalization also derives requirements from tools, images and output
 * format; those must route exactly as the content alone does.
 */
export function explicitRequirements(request: Partial<LLMRequest>): NonNullable<LLMRequest['routingRequirements']> {
  const stated = request.routingRequirements;
  if (!stated) return {};
  const format = request.response_format?.type;
  const hasTools = (request.tools?.length ?? 0) > 0 || (request.messages ?? []).some(message =>
    (message.toolCalls?.length ?? 0) > 0 || (message.toolResults?.length ?? 0) > 0);
  return {
    ...(stated.vision && !request.images?.length ? { vision: true } : {}),
    ...(stated.toolCalling && !hasTools ? { toolCalling: true } : {}),
    ...(stated.structuredOutput && format !== 'json_object' && format !== 'json_schema' ? { structuredOutput: true } : {}),
  };
}

export function hasExplicitRequirements(request: Partial<LLMRequest>): boolean {
  return Object.keys(explicitRequirements(request)).length > 0;
}
