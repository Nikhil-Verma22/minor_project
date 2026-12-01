/**
 * IndexedDB Schema & Store Names.
 */

export const DB_NAME = 'workspace_retrieval_db';
export const DB_VERSION = 3;

export const STORES = {
  WORKSPACES: 'workspaces',
  SEQUENCES: 'sequences',
  FRAMES: 'frames',
  OBJECT_INSTANCES: 'objectInstances',
  OBJECT_OBSERVATIONS: 'objectObservations',
  RELATIONSHIPS: 'relationships',
  GRAPH_EVENTS: 'graphEvents',
  VLM_CANDIDATES: 'vlmCandidates',
  QUERY_HISTORY: 'queryHistory',
  APP_SETTINGS: 'appSettings',
  SESSION_LOGS: 'sessionLogs',
  // v3: Selective Scene-Graph Memory
  MEMORY_LEDGER: 'memoryLedger',
  EDGE_TRACKS: 'edgeTracks',
} as const;
