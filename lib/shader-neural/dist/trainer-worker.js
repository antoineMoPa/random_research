import { createReference } from './reference.js';
let run;
function send(message, transfer = []) {
    self.postMessage(message, { transfer });
}
self.onmessage = ({ data }) => {
    try {
        if (data.type === 'init') {
            const { graph, weights, seed, loss, optimizer } = data;
            const model = createReference(graph, weights, seed);
            run = (inputs, targets, learningRate) => {
                const update = model.step(inputs, targets, loss, { ...optimizer, learningRate });
                const latest = weights.slice();
                send({ type: 'step', weights: latest, ...update }, [latest.buffer]);
            };
        }
        else {
            if (!run)
                throw new Error('Trainer is not initialized');
            run(data.inputs, data.targets, data.learningRate);
        }
    }
    catch (error) {
        send({ type: 'error', message: error instanceof Error ? error.message : String(error), fatal: !run });
    }
};
