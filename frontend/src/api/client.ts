import { CheckpointItem, SystemHealth, TripSessionSummary } from '../types/travel';

export interface SSECallbacks {
  onEvent: (eventName: string, data: Record<string, unknown>) => void;
  onError?: (err: string) => void;
  onFinish?: () => void;
}

async function consumeSSEStream(response: Response, callbacks: SSECallbacks): Promise<void> {
  if (!response.ok || !response.body) {
    throw new Error(`HTTP ${response.status}: ${await response.text()}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() || '';

    for (const block of blocks) {
      if (!block.trim()) continue;
      let eventName = 'message';
      const dataLines: string[] = [];
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length > 0) {
        try {
          const parsed = JSON.parse(dataLines.join('\n'));
          callbacks.onEvent(eventName, parsed);
        } catch {
          // Ignore non-JSON ping comments
        }
      }
    }
  }
  callbacks.onFinish?.();
}

export async function startTripStream(
  query: string,
  autoApprove: boolean,
  callbacks: SSECallbacks,
): Promise<void> {
  const idemKey = `idem_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const resp = await fetch('/api/v1/trips/stream', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Idempotency-Key': idemKey,
    },
    body: JSON.stringify({ query, auto_approve: autoApprove }),
  });
  await consumeSSEStream(resp, callbacks);
}

export async function resumeTripStream(
  threadId: string,
  payload: unknown,
  callbacks: SSECallbacks,
): Promise<void> {
  const resp = await fetch(`/api/v1/trips/${threadId}/resume`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ payload }),
  });
  await consumeSSEStream(resp, callbacks);
}

export async function replayCheckpointStream(
  threadId: string,
  checkpointId: string,
  outlineOverride: Record<string, unknown> | undefined,
  callbacks: SSECallbacks,
): Promise<void> {
  const resp = await fetch(`/api/v1/trips/${threadId}/replay`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ checkpoint_id: checkpointId, outline_override: outlineOverride }),
  });
  await consumeSSEStream(resp, callbacks);
}

export async function attachActiveTripStream(
  threadId: string,
  callbacks: SSECallbacks,
): Promise<void> {
  const resp = await fetch(`/api/v1/trips/${threadId}/events`, {
    method: 'GET',
  });
  await consumeSSEStream(resp, callbacks);
}

export async function continueStrandedTripStream(
  threadId: string,
  callbacks: SSECallbacks,
): Promise<void> {
  const resp = await fetch(`/api/v1/trips/${threadId}/continue`, {
    method: 'POST',
  });
  await consumeSSEStream(resp, callbacks);
}

export async function sendChatFollowUpStream(
  threadId: string,
  message: string,
  callbacks: SSECallbacks,
): Promise<void> {
  const resp = await fetch(`/api/v1/trips/${threadId}/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message }),
  });
  await consumeSSEStream(resp, callbacks);
}

export async function deleteTripSession(threadId: string): Promise<void> {
  await fetch(`/api/v1/trips/${threadId}`, { method: 'DELETE' });
}

export async function clearAllTripSessions(): Promise<void> {
  await fetch('/api/v1/trips', { method: 'DELETE' });
}

export async function fetchHealth(): Promise<SystemHealth> {
  const r = await fetch('/api/v1/health');
  return r.json();
}

export async function updateRuntimeKeys(payload: {
  llm_api_key?: string;
  llm_base_url?: string;
  llm_model?: string;
  amap_api_key?: string;
  persist_to_env?: boolean;
}): Promise<SystemHealth> {
  const r = await fetch('/api/v1/config/runtime', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return r.json();
}

export async function fetchSessions(): Promise<TripSessionSummary[]> {
  const r = await fetch('/api/v1/trips');
  const data = await r.json();
  return data.items || [];
}

export async function fetchTripDetail(threadId: string): Promise<Record<string, unknown>> {
  const r = await fetch(`/api/v1/trips/${threadId}`);
  return r.json();
}

export async function fetchCheckpoints(threadId: string): Promise<CheckpointItem[]> {
  const r = await fetch(`/api/v1/trips/${threadId}/checkpoints`);
  const data = await r.json();
  return data.checkpoints || [];
}

export async function searchKnowledgeBase(query: string, city: string): Promise<Record<string, unknown>> {
  const r = await fetch('/api/v1/kb/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, city, top_n: 5 }),
  });
  return r.json();
}

export async function invokeMCPTool(
  toolName: string,
  args: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const r = await fetch('/api/v1/mcp/invoke', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ tool_name: toolName, arguments: args }),
  });
  return r.json();
}
