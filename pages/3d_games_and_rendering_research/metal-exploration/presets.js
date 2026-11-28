// Explicit material, finish, form, and study mappings. F0 values are linear RGB proxies.
window.MetalPresets = {
metals: {
 steel:{name:'Steel',f0:[.56,.57,.58],oxide:[.12,.026,.008]},
 iron:{name:'Iron',f0:[.56,.57,.58],oxide:[.085,.022,.006]},
 aluminum:{name:'Aluminum',f0:[.913,.922,.924],oxide:[.42,.44,.46]},
 copper:{name:'Copper',f0:[.955,.638,.538],oxide:[.035,.24,.16]},
 bronze:{name:'Bronze',f0:[.70,.46,.22],oxide:[.055,.20,.12]},
 gold:{name:'Gold',f0:[1,.766,.336],oxide:[.24,.16,.04]},
 silver:{name:'Silver',f0:[.972,.960,.915],oxide:[.035,.03,.026]},
 chrome:{name:'Chrome',f0:[.55,.556,.554],oxide:[.18,.2,.20]},
 lead:{name:'Lead',f0:[.43,.46,.49],oxide:[.17,.18,.2]}
},
shapes:{ingot:{id:0,name:'Solid ingot'},sheet:{id:1,name:'Flat sheet'},sphere:{id:2,name:'Sphere'},wire:{id:3,name:'Stranded wire'},pan:{id:4,name:'Pan'}},
finishes:{
 polished:{id:0,name:'Polished',roughness:.12,anisotropy:0,strength:.25},
 brushed:{id:1,name:'Linear brushed',roughness:.29,anisotropy:.75,strength:.6},
 satin:{id:2,name:'Satin',roughness:.43,anisotropy:.3,strength:.4},
 hammered:{id:3,name:'Hammered',roughness:.28,anisotropy:0,strength:.7},
 cast:{id:4,name:'Cast / pitted',roughness:.63,anisotropy:.05,strength:.9}
},
tangentModes:{linear:0,radial:1,wire:2},
viewModes:{shaded:0,height:1,normals:2,roughness:3,metalness:4,paint:5,oxide:6,tangent:7},
studies:{
 machined:{name:'Machined steel',metal:'steel',shape:'ingot',finish:'brushed',tangent:'linear',corrosion:0,paint:0,scratches:.16,note:'Fine directional grooves and sparse scratches. The tangent view reveals the direction of the anisotropic lobe.'},
 bullion:{name:'Gold bullion',metal:'gold',shape:'ingot',finish:'polished',tangent:'linear',corrosion:0,paint:0,scratches:.2,note:'Colored conductor reflection with small surface marks. Gold discoloration is an artistic dirt proxy, not iron rust.'},
 chrome:{name:'Polished chrome',metal:'chrome',shape:'sphere',finish:'polished',tangent:'linear',corrosion:0,paint:0,scratches:0,note:'A reflection test: rotate the world map, then raise roughness to broaden and soften the reflected lights.'},
 brushed:{name:'Brushed aluminum',metal:'aluminum',shape:'sheet',finish:'brushed',tangent:'linear',corrosion:0,paint:0,scratches:.08,note:'Anisotropic reflection and groove relief are separate controls. Compare their changes in the directional FFT.'},
 wires:{name:'Copper wires',metal:'copper',shape:'wire',finish:'brushed',tangent:'wire',corrosion:.05,paint:0,scratches:.15,note:'Twisted strands with a tangent following the wire axis. Oxidation uses a green copper-patina proxy.'},
 pan:{name:'Rusted iron pan',metal:'iron',shape:'pan',finish:'cast',tangent:'radial',corrosion:.66,paint:0,scratches:.3,note:'Rough cast iron and patchy oxide. Inspect metalness to see which regions lose the conductor response.'},
 painted:{name:'Chipped red paint',metal:'iron',shape:'sheet',finish:'satin',tangent:'linear',corrosion:.6,paint:.6,scratches:.6,note:'Dielectric paint covers the metal. Gaps expose rough oxide and bare substrate; paint roughness is independent.'},
 bronze:{name:'Hammered bronze',metal:'bronze',shape:'sphere',finish:'hammered',tangent:'linear',corrosion:.25,paint:0,scratches:.12,note:'Broad height variations perturb the normal, while the reflection lobe keeps its own roughness.'}
}
};
