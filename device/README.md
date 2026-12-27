# Device

Nothing is built yet. This folder is reserved for the physical sensor:

- `firmware/`: reads the sensors and sends `sugar_sample_t` records (see `../protocol/sample.h`)
- `hardware/`: schematics, board layout and enclosure

The simulator's results set the starting requirements. See **Results** in the main README
before choosing parts, particularly for optical noise and number of wavelengths.

Work on the bench with liquid samples of known glucose first. Lasers and LEDs at these
wavelengths are invisible and can injure eyes, so check the laser class of every part.
