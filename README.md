# eaw-blood

A standalone, offline **Star Wars: Empire at War**-inspired 3D space RTS & Galactic Conquest game for macOS, written in [Blood](https://github.com/anomalyco/blood) + native Apple Metal.

No browser, no Electron, no Steam install required — double-click `eaw-blood.app` and play immediately offline. All 3D ship meshes, planet shaders, and Star Wars-inspired sound effects are synthesized directly in code, keeping the entire native `.app` bundle under **1 MB**.

## Features

- **3D Space Skirmish (Galactic Empire vs Rebel Alliance)** across 4 iconic orbit maps (*Endor*, *Yavin IV*, *Coruscant*, *Tatooine*)
- **Procedural 3D Star Wars Fleet Meshes** generated in pure Blood:
  - **Galactic Empire:** Imperial Star Destroyer (bridge tower + twin deflector domes), Victory Cruiser, Tartan Patrol Cruiser, TIE Fighter, TIE Bomber, Imperial Space Station
  - **Rebel Alliance:** Mon Calamari MC80 Cruiser, Nebulon-B Frigate, Corellian Corvette, X-Wing, Y-Wing, Rebel Space Station
- **Classic Empire at War Combat Mechanics:**
  - **Destructible Hardpoints** (`Shield Generator`, `Turbolasers`, `Ion Cannon`, `Engines`, `Hangar Bay`) — right-click enemy hardpoint pips directly in 3D space to cripple enemy capital ships subsystem by subsystem
  - **Translucent Fresnel Deflector Shields** that recharge while the Shield Generator is intact (and **Proton Torpedoes** from TIE Bombers / Y-Wings bypass shields to snipe hardpoints!)
  - **Auto-launching Hangar Squadrons**, **Hyperspace Reinforcements** with jump streaks, **Tibanna Mining Asteroids**, and **Tech 1–4 Space Station Upgrades**
  - **Tactical Enemy Fleet AI Commander** that upgrades tech, captures mines, builds counter-fleets, and focuses wounded capital ships
- **Galactic Conquest Mode:** 10-planet 3D spinning star map connected by hyperspace lanes (*Coruscant, Kuat, Corellia, Endor, Naboo, Tatooine, Sullust, Hoth, Yavin IV, Mon Cala*) with daily planetary income, orbital shipyards, hyperspace fleet invasions, and seamless transitions into live 3D Space Battles
- **Procedural CoreAudio SFX Synthesizer** written in pure Blood (red/green lasers, heavy turbolasers, ion zaps, TIE fighter screeches, shield hits, hyperspace jumps, explosions)

## Controls

| Input | Action |
|---|---|
| `Left Click` / `Left Drag` | Select ship / drag-box select fleet |
| `Right Click` | Move formation / attack enemy / target specific enemy hardpoint pip |
| `Right Drag` or `Q` / `E` | Orbit 3D camera |
| `W` `A` `S` `D` | Pan camera |
| `Scroll Wheel` | Zoom camera in / out |
| `Space` | Tactical pause / resume |
| `C` | Toggle Empire at War Cinematic Camera |
| `Cmd + A` | Select all combat ships |
| `Ctrl/Cmd + 1..9` / `1..9` | Assign / recall fleet control group |
| `M` | Mute / unmute synthesized audio |
| `Esc` | Cancel reinforcement drop / clear selection |

## Build & Play

Requires Apple Silicon macOS with Xcode Command Line Tools and Blood `0.0.23`:

```sh
blood test
sh tools/bundle.sh
open build/eaw-blood.app
```

## Architecture

| File | Role |
|---|---|
| `math.blood` | Deterministic 3D vectors, column-major Metal matrices, trig, ray projection, PRNG |
| `types.blood` | Factions, 13 ship/station specs, hardpoint layouts, battle maps |
| `meshes.blood` | Procedural 3D triangle mesh generator for all ships, stations, planets, asteroids, and shields |
| `camera.blood` | 3D RTS tactical camera, plane raycasting, and Cinematic Camera orbit |
| `sim.blood` | Fixed-timestep 3D space skirmish simulation (hardpoints, shields, hangars, hyperspace, economy) |
| `ai.blood` | Enemy fleet AI commander |
| `galactic.blood` | 10-planet Galactic Conquest strategic map, fleet transits, and invasion triggers |
| `audio.blood` | Pure Blood 44.1 kHz procedural SFX synthesizer |
| `hud.blood` | Main menu, Space Skirmish HUD, minimap, hardpoint inspector, and Galactic Conquest UI |
| `render_types.blood`, `mac.blood`, `mac/eaw_mac.m` | Thin AppKit + Metal 3D/HUD + CoreAudio platform bridge |
| `main.blood` | Top-level game loop, input routing, and Metal render packet builder |
