import { readMemoir } from './adapter.mjs';

// Add a decoder here to expose another model in the import dialog. A decoder
// returns normalized episodes; model-specific fields stay out of the player.
export const models = [
  { id: 'memoir', label: 'Memoir', decode: readMemoir },
];
