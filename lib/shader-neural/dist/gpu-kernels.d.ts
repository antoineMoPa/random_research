import { type Graph, type Node } from './graph.js';
type Read = (tensor: number, column: string) => string;
export declare const floatLiteral: (value: number) => string;
export declare function forwardKernel(node: Node, nodes: Node[], read: Read, index: number): string;
export declare function backwardKernel(child: number, input: number, graph: Graph, read: Read, gradient: Read): string;
export declare function parameterKernels(graph: Graph, read: Read, gradient: Read): {
    offset: number;
    size: number;
    source: string;
}[];
export {};
