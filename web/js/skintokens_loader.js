import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const MESH_ACCEPT = ".glb,.gltf,.obj,.fbx";

app.registerExtension({
	name: "SkinTokens.GLBLoader",
	async beforeRegisterNodeDef(nodeType, nodeData) {
		if (nodeData?.name !== "SkinTokensGLBLoader") return;

		const onNodeCreated = nodeType.prototype.onNodeCreated;
		nodeType.prototype.onNodeCreated = function () {
			const result = onNodeCreated?.apply(this, arguments);

			const input = document.createElement("input");
			input.type = "file";
			input.accept = MESH_ACCEPT;
			input.style.display = "none";
			document.body.appendChild(input);
			this._meshFileInput = input;

			input.addEventListener("change", async () => {
				const file = input.files[0];
				input.value = "";
				if (!file) return;

				const body = new FormData();
				body.append("image", file);
				body.append("subfolder", "3d");
				body.append("type", "input");

				try {
					const resp = await api.fetchApi("/upload/image", { method: "POST", body });
					if (resp.status !== 200) {
						alert(`Mesh upload failed: ${resp.status} ${resp.statusText}`);
						return;
					}
					const data = await resp.json();
					const value = data.subfolder ? `${data.subfolder}/${data.name}` : data.name;
					const combo = this.widgets.find((w) => w.name === "model_file");
					if (combo) {
						if (!combo.options.values.includes(value)) combo.options.values.push(value);
						combo.value = value;
						combo.callback?.(value);
					}
					app.graph.setDirtyCanvas(true);
				} catch (err) {
					alert(`Mesh upload failed: ${err}`);
				}
			});

			this.addWidget("button", "Load mesh file...", null, () => input.click());

			const onRemoved = this.onRemoved;
			this.onRemoved = function () {
				input.remove();
				return onRemoved?.apply(this, arguments);
			};

			return result;
		};
	},
});
